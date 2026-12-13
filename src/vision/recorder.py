"""
Phase 7: Backpressured Asynchronous Video Recorder & Compact ROI HUD Renderer.

Addresses Phase 6 recording bottlenecks while guaranteeing zero silent frame drops:
- `CompactHUDRenderer`: Draws bounding boxes, track IDs, class labels, and a single
  compact ROI-blended top telemetry banner (eliminating full-frame `cv2.addWeighted`
  memory copies and bandwidth contention with ONNX Runtime).
- `AsyncVideoRecorder`: Offloads `cv2.VideoWriter.write()` onto a dedicated worker
  thread fed by a bounded `queue.Queue(maxsize=...)` using blocking backpressure
  (`queue.put(frame, block=True)`), surfacing any writer errors immediately, and
  verifying `frames_written == frames_submitted` upon `close()`.
"""

import queue
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

try:
    import av  # PyAV for multi-threaded CPU H.264 decoding + libswscale
except ImportError:
    av = None

from vision.detector import CLASS_COLORS


class CompactHUDRenderer:
    """Lightweight ROI-blended HUD renderer optimized for real-time CPU recording."""

    @staticmethod
    def render(
        display_frame: np.ndarray,
        detections: List[Any],
        native_shape: Tuple[int, int],
        fps: float,
        inference_ms: float,
        model_name: str,
        device: str = "cpu",
        tracker_name: str = "ByteTrack+EMA",
        active_tracks: Optional[int] = None,
        copy_frame: bool = True,
    ) -> np.ndarray:
        canvas = display_frame.copy() if copy_frame else display_frame
        disp_h, disp_w = canvas.shape[:2]
        native_h, native_w = native_shape
        scale_x = disp_w / native_w if native_w > 0 else 1.0
        scale_y = disp_h / native_h if native_h > 0 else 1.0

        thickness = 2 if disp_w >= 600 else 1
        font_scale = max(0.38, min(0.55, disp_w / 1100.0))
        counts: Dict[str, int] = {}

        for det in detections:
            x1_n, y1_n, x2_n, y2_n = det.bbox
            x1 = max(0, min(disp_w - 1, int(x1_n * scale_x)))
            y1 = max(0, min(disp_h - 1, int(y1_n * scale_y)))
            x2 = max(0, min(disp_w - 1, int(x2_n * scale_x)))
            y2 = max(0, min(disp_h - 1, int(y2_n * scale_y)))

            counts[det.class_name] = counts.get(det.class_name, 0) + 1
            color = CLASS_COLORS.get(det.class_name, (0, 255, 0))
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)

            if hasattr(det, "track_id"):
                tag = "[P]" if getattr(det, "is_coasted", False) else ("[R]" if getattr(det, "is_low_conf_recovered", False) else "")
                label = f"{det.class_name.upper()} #{det.track_id} {int(det.confidence * 100)}%{tag}"
            else:
                label = f"{det.class_name.upper()} {int(det.confidence * 100)}%"

            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
            by1 = max(0, y1 - th - 6)
            bx2 = min(disp_w, x1 + tw + 6)
            cv2.rectangle(canvas, (x1, by1), (bx2, y1), color, -1)
            txt_col = (0, 0, 0) if color in ((255, 255, 0), (0, 215, 255), (0, 255, 0)) else (255, 255, 255)
            cv2.putText(canvas, label, (x1 + 3, max(th + 2, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, font_scale, txt_col, 1, cv2.LINE_AA)

        # ROI-only alpha blend for header bar (never copies full frame)
        bar_h = min(54, disp_h)
        roi = canvas[:bar_h, :]
        dark = np.full_like(roi, (16, 18, 22))
        cv2.addWeighted(dark, 0.72, roi, 0.28, 0, dst=roi)
        cv2.line(canvas, (0, bar_h - 1), (disp_w, bar_h - 1), (0, 220, 110), 1)

        trk_count = active_tracks if active_tracks is not None else len(detections)
        hdr_scale = max(0.36, min(0.52, disp_w / 1200.0))
        line1 = f"SMART RIDER CPU | {model_name} | {device.upper()} | {fps:.1f} FPS ({inference_ms:.1f}ms) | Tracks: {trk_count}"
        counts_txt = " | ".join(f"{k}:{v}" for k, v in counts.items()) if counts else "No targets"
        line2 = f"Tracker: {tracker_name} | {counts_txt}"
        cv2.putText(canvas, line1, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, hdr_scale, (0, 255, 140), 1, cv2.LINE_AA)
        cv2.putText(canvas, line2, (8, 42), cv2.FONT_HERSHEY_SIMPLEX, hdr_scale, (235, 235, 235), 1, cv2.LINE_AA)
        return canvas


class AsyncVideoRecorder:
    """
    Bounded-queue asynchronous MP4 recorder with controlled backpressure.

    Guarantees:
    - Never drops frames (blocks when `queue_size` is full).
    - Surfaces writer/codec errors on `submit()` and `close()`.
    - Joins worker thread and releases `cv2.VideoWriter` cleanly on `close()`.
    """

    def __init__(
        self,
        output_path: str | Path,
        fps: float,
        frame_size: Tuple[int, int],
        codec: str = "mp4v",
        queue_size: int = 32,
    ) -> None:
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.fps = float(fps) if fps and fps > 0 else 25.0
        self.frame_size = (int(frame_size[0]), int(frame_size[1]))  # (width, height)
        self.codec = codec
        self.queue_size = max(1, int(queue_size))

        fourcc = cv2.VideoWriter_fourcc(*self.codec)
        self._writer = cv2.VideoWriter(str(self.output_path), fourcc, self.fps, self.frame_size)
        if not self._writer.isOpened():
            raise RuntimeError(f"Failed to open VideoWriter for {self.output_path} (codec={self.codec}, size={self.frame_size})")

        self._queue: queue.Queue = queue.Queue(maxsize=self.queue_size)
        self._sentinel = object()
        self._error: Optional[BaseException] = None
        self._closed = False

        self.frames_submitted: int = 0
        self.frames_written: int = 0
        self.backpressure_waits: int = 0
        self.total_write_ms: float = 0.0

        self._thread = threading.Thread(target=self._worker, name="AsyncVideoRecorder", daemon=True)
        self._thread.start()

    def _worker(self) -> None:
        try:
            while True:
                item = self._queue.get()
                try:
                    if item is self._sentinel:
                        return
                    t0 = time.perf_counter()
                    if item.shape[1] != self.frame_size[0] or item.shape[0] != self.frame_size[1]:
                        raise ValueError(
                            f"Frame dimensions {(item.shape[1], item.shape[0])} do not match VideoWriter {self.frame_size}"
                        )
                    self._writer.write(item)
                    self.total_write_ms += (time.perf_counter() - t0) * 1000.0
                    self.frames_written += 1
                finally:
                    self._queue.task_done()
        except BaseException as exc:
            self._error = exc
            # Drain remaining items so producer isn't deadlocked if close() wasn't called yet
            while True:
                try:
                    rem = self._queue.get_nowait()
                    self._queue.task_done()
                    if rem is self._sentinel:
                        break
                except queue.Empty:
                    break

    def write(self, frame: np.ndarray) -> None:
        if self._closed:
            raise RuntimeError("Cannot write to a closed AsyncVideoRecorder.")
        if self._error is not None:
            raise RuntimeError(f"AsyncVideoRecorder worker failed: {self._error}") from self._error
        if self._queue.full():
            self.backpressure_waits += 1
        self._queue.put(frame, block=True)
        self.frames_submitted += 1
        if self._error is not None:
            raise RuntimeError(f"AsyncVideoRecorder worker failed: {self._error}") from self._error

    def close(self) -> Dict[str, Any]:
        if self._closed:
            return {
                "frames_submitted": self.frames_submitted,
                "frames_written": self.frames_written,
                "backpressure_waits": self.backpressure_waits,
                "avg_write_ms": (self.total_write_ms / self.frames_written) if self.frames_written else 0.0,
            }
        self._closed = True
        try:
            if self._thread.is_alive():
                self._queue.put(self._sentinel, block=True)
                self._queue.join()
                self._thread.join(timeout=30.0)
                if self._thread.is_alive():
                    raise TimeoutError("AsyncVideoRecorder worker thread did not terminate cleanly.")
        finally:
            self._writer.release()

        if self._error is not None:
            raise RuntimeError(f"AsyncVideoRecorder encountered an encoding error: {self._error}") from self._error
        if self.frames_written != self.frames_submitted:
            raise RuntimeError(
                f"Frame count mismatch in AsyncVideoRecorder: submitted={self.frames_submitted}, written={self.frames_written}"
            )

        return {
            "frames_submitted": self.frames_submitted,
            "frames_written": self.frames_written,
            "backpressure_waits": self.backpressure_waits,
            "avg_write_ms": (self.total_write_ms / self.frames_written) if self.frames_written else 0.0,
        }


class AsyncVideoDecoder:
    """
    Bounded-queue asynchronous video decoder with PyAV multi-threaded H.264 decoding
    and direct libswscale downscaling to target dimensions (or OpenCV fallback).

    Guarantees:
    - Preserves strict FIFO frame order via `queue.Queue`.
    - Uses blocking backpressure so zero frames are dropped.
    - Surfaces decoder worker exceptions cleanly on `read()` and `close()`.
    """

    def __init__(
        self,
        video_path: str | Path,
        max_edge: int = 640,
        queue_size: int = 8,
        av_threads: int = 3,
        backend: str = "pyav",
        max_frames: int = 0,
    ) -> None:
        self.video_path = Path(video_path)
        if not self.video_path.exists():
            raise FileNotFoundError(f"Video not found: {self.video_path}")

        self.max_edge = int(max_edge)
        self.queue_size = max(1, int(queue_size))
        self.av_threads = int(av_threads)
        self.max_frames = max(0, int(max_frames))

        if backend == "pyav" and av is None:
            backend = "cv2"
        if backend not in ("pyav", "cv2"):
            raise ValueError(f"Unsupported decoder backend '{backend}'; expected 'pyav' or 'cv2'.")
        self.backend_used = backend

        self._container = None
        self._stream = None
        self._cap = None

        if self.backend_used == "pyav":
            self._container = av.open(str(self.video_path))
            if not self._container.streams.video:
                self._container.close()
                raise RuntimeError(f"No video stream found in {self.video_path}")
            self._stream = self._container.streams.video[0]
            self._stream.codec_context.thread_type = "AUTO"
            if self.av_threads >= 0:
                self._stream.codec_context.thread_count = self.av_threads
            src_w = int(self._stream.codec_context.width)
            src_h = int(self._stream.codec_context.height)
            self.fps = float(self._stream.average_rate) if self._stream.average_rate else 25.0
            stream_frames = int(self._stream.frames or 0)
            if stream_frames <= 0:
                probe = cv2.VideoCapture(str(self.video_path))
                stream_frames = int(probe.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                probe.release()
            self.expected_total_frames = stream_frames
        else:
            self._cap = cv2.VideoCapture(str(self.video_path))
            if not self._cap.isOpened():
                raise RuntimeError(f"Failed to open input video: {self.video_path}")
            src_w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            src_h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self.fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 25.0)
            self.expected_total_frames = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        self.src_size: Tuple[int, int] = (src_w, src_h)
        if self.max_edge <= 0 or max(src_w, src_h) <= self.max_edge:
            tw, th = src_w & ~1, src_h & ~1
        else:
            scale = self.max_edge / float(max(src_w, src_h))
            tw = max(2, int(round(src_w * scale)) & ~1)
            th = max(2, int(round(src_h * scale)) & ~1)
        self.target_size: Tuple[int, int] = (tw, th)

        self._queue: queue.Queue = queue.Queue(maxsize=self.queue_size)
        self._sentinel = object()
        self._stop_event = threading.Event()
        self._error: Optional[BaseException] = None
        self._eof = False
        self._closed = False

        self.frames_decoded: int = 0
        self.frames_consumed: int = 0
        self.backpressure_waits: int = 0
        self.total_decode_ms: float = 0.0
        self.total_consumer_wait_ms: float = 0.0

        self._thread = threading.Thread(target=self._worker, name="AsyncVideoDecoder", daemon=True)
        self._thread.start()

    def _put_frame(self, frame: np.ndarray) -> bool:
        if self._queue.full():
            self.backpressure_waits += 1
        while not self._stop_event.is_set():
            try:
                self._queue.put(frame, timeout=0.05)
                return True
            except queue.Full:
                continue
        return False

    def _worker(self) -> None:
        tw, th = self.target_size
        try:
            if self.backend_used == "pyav":
                for frame in self._container.decode(self._stream):
                    if self._stop_event.is_set():
                        break
                    t0 = time.perf_counter()
                    bgr = frame.to_ndarray(format="bgr24", width=tw, height=th)
                    self.total_decode_ms += (time.perf_counter() - t0) * 1000.0
                    self.frames_decoded += 1
                    if not self._put_frame(bgr):
                        break
                    if self.max_frames > 0 and self.frames_decoded >= self.max_frames:
                        break
            else:
                while not self._stop_event.is_set():
                    t0 = time.perf_counter()
                    ret, raw = self._cap.read()
                    if not ret or raw is None:
                        break
                    if (raw.shape[1], raw.shape[0]) != (tw, th):
                        bgr = cv2.resize(raw, (tw, th), interpolation=cv2.INTER_LINEAR)
                    else:
                        bgr = raw
                    self.total_decode_ms += (time.perf_counter() - t0) * 1000.0
                    self.frames_decoded += 1
                    if not self._put_frame(bgr):
                        break
                    if self.max_frames > 0 and self.frames_decoded >= self.max_frames:
                        break
        except BaseException as exc:
            self._error = exc
        finally:
            while not self._stop_event.is_set():
                try:
                    self._queue.put(self._sentinel, timeout=0.05)
                    break
                except queue.Full:
                    continue
            if self._container is not None:
                try:
                    self._container.close()
                except Exception:
                    pass
                self._container = None
            if self._cap is not None:
                try:
                    self._cap.release()
                except Exception:
                    pass
                self._cap = None

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        if self._closed:
            raise RuntimeError("Cannot read from a closed AsyncVideoDecoder.")
        if self._error is not None:
            raise RuntimeError(f"AsyncVideoDecoder worker failed: {self._error}") from self._error
        if self._eof:
            return False, None

        t0 = time.perf_counter()
        item = self._queue.get()
        self.total_consumer_wait_ms += (time.perf_counter() - t0) * 1000.0

        if self._error is not None:
            raise RuntimeError(f"AsyncVideoDecoder worker failed: {self._error}") from self._error
        if item is self._sentinel:
            self._eof = True
            return False, None
        self.frames_consumed += 1
        return True, item

    def close(self) -> Dict[str, Any]:
        if self._closed:
            return self.stats()
        self._closed = True
        self._stop_event.set()
        # Drain queue so producer never stalls on exit
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        if self._thread.is_alive():
            self._thread.join(timeout=10.0)
        if self._container is not None:
            try:
                self._container.close()
            except Exception:
                pass
            self._container = None
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None
        if self._error is not None:
            raise RuntimeError(f"AsyncVideoDecoder encountered a decoding error: {self._error}") from self._error
        return self.stats()

    def stats(self) -> Dict[str, Any]:
        return {
            "backend": self.backend_used,
            "frames_decoded": self.frames_decoded,
            "frames_consumed": self.frames_consumed,
            "backpressure_waits": self.backpressure_waits,
            "avg_decode_ms": (self.total_decode_ms / self.frames_decoded) if self.frames_decoded else 0.0,
            "total_consumer_wait_ms": self.total_consumer_wait_ms,
            "avg_consumer_wait_ms": (self.total_consumer_wait_ms / self.frames_consumed) if self.frames_consumed else 0.0,
        }

    def __enter__(self) -> "AsyncVideoDecoder":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
