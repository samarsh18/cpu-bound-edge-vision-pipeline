"""
Phase 7: Final Edge Deployment Pipeline (CPU-Only ONNX Runtime + ByteTrack + Async Recording).

Integrates:
  Video Input (streaming)
  -> Resize / Preprocess (single-pass max-edge downscale)
  -> ONNXRuntimeDetector (CPUExecutionProvider exclusively) or PyTorch fallback
  -> Detection Postprocessing (NMS, 4-class mapping, coordinate scaling)
  -> ByteTrack + TemporalTrackSmoother (Phase 3.1 tracker.py unchanged)
  -> CompactHUDRenderer (ROI-blended telemetry + bounding boxes)
  -> AsyncVideoRecorder (bounded backpressured queue, zero silent drops)

Supports three benchmark configurations:
  - `--mode core`   : Measures A (Core Vision) & B (Decode + Core Vision), `--no-save`
  - `--mode record` : Measures C (Full Annotated Recording) + A/B stage timings, saves MP4
"""

import argparse
import csv
import logging
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import psutil
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vision.detector import HUDVisualizer, ObjectDetector
from vision.onnx_adapter import COCO_ROAD_CLASSES, FOUR_CLASS_NAMES, ONNXRuntimeDetector
from vision.recorder import AsyncVideoRecorder, CompactHUDRenderer
from vision.tracker import ObjectTracker, TrackedObject, _bbox_iou

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("Phase7Deploy")

VIDEO_DIR = PROJECT_ROOT / "video"
DEFAULT_OUT_DIR = PROJECT_ROOT / "output" / "phase7_final_videos"
DEFAULT_MODELS = {
    "int8": PROJECT_ROOT / "models" / "phase6_exports" / "yolo26n_phase5_1_int8_qop.onnx",
    "fp32": PROJECT_ROOT / "models" / "phase6_exports" / "yolo26n_phase5_1_fp32.onnx",
    "orig_pt": PROJECT_ROOT / "models" / "yolo26n.pt",
}
ALL_VIDEOS = [f"video{i}.mp4" for i in range(1, 9)]


def resize_max_edge(frame: np.ndarray, max_edge: int) -> np.ndarray:
    """Downscales `frame` so longest side <= `max_edge` with even dimensions."""
    if max_edge <= 0:
        return frame
    h, w = frame.shape[:2]
    long_edge = max(h, w)
    if long_edge <= max_edge:
        return frame
    scale = max_edge / float(long_edge)
    new_w = max(2, int(round(w * scale)) & ~1)
    new_h = max(2, int(round(h * scale)) & ~1)
    return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)


def compute_even_dims(src_w: int, src_h: int, max_edge: int) -> Tuple[int, int]:
    if max_edge <= 0 or max(src_w, src_h) <= max_edge:
        return src_w & ~1, src_h & ~1
    scale = max_edge / float(max(src_w, src_h))
    return max(2, int(round(src_w * scale)) & ~1), max(2, int(round(src_h * scale)) & ~1)


def verify_recorded_video(video_path: Path, expected_frames: int) -> Tuple[int, Tuple[int, int], float]:
    """Re-opens written MP4 to verify non-empty file, frame count, and dimensions."""
    if not video_path.exists() or video_path.stat().st_size <= 0:
        raise RuntimeError(f"Output video missing or empty: {video_path}")
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open output video for verification: {video_path}")
    try:
        actual_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        cap.release()
    if actual_frames != expected_frames:
        raise RuntimeError(
            f"Frame count mismatch in {video_path}: expected={expected_frames}, actual={actual_frames}"
        )
    size_mb = video_path.stat().st_size / (1024.0 * 1024.0)
    return actual_frames, (w, h), size_mb


def build_tracker(
    weights_path: Path,
    conf: float = 0.35,
    smooth_alpha: float = 0.45,
    holdover: int = 2,
    intra_op_threads: int = 6,
) -> Tuple[ObjectTracker, float]:
    """Instantiates CPU-only detector (ONNX Runtime or PyTorch fallback) + unchanged Phase 3.1 tracker."""
    if weights_path.suffix.lower() == ".onnx":
        detector = ONNXRuntimeDetector(
            model_path=weights_path,
            conf_threshold=conf,
            iou_threshold=0.70,
            max_det=300,
            intra_op_threads=intra_op_threads,
            inter_op_threads=1,
        )
        load_ms = detector.load_time_ms
    else:
        t0 = time.perf_counter()
        detector = ObjectDetector(
            model_name=str(weights_path),
            device="cpu",
            conf_threshold=conf,
            target_classes=COCO_ROAD_CLASSES,
        )
        if len(getattr(detector.model, "names", {})) == 4:
            detector.target_classes = FOUR_CLASS_NAMES
        load_ms = (time.perf_counter() - t0) * 1000.0

    tracker = ObjectTracker(
        detector=detector,
        tracker_type="bytetrack.yaml",
        max_history=30,
        max_lost_frames=30,
        smooth_alpha=smooth_alpha,
        holdover_frames=holdover,
        low_conf_recovery=True,
    )
    return tracker, load_ms


def warmup_pipeline(tracker: ObjectTracker, imgsz: int = 640, num_frames: int = 3) -> None:
    dummy = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
    for i in range(num_frames):
        tracker.track(dummy, frame_index=i, timestamp=0.0, imgsz=imgsz)
    tracker.reset()


def process_video(
    video_path: Path,
    tracker: ObjectTracker,
    mode: str,
    out_dir: Path,
    run_label: str,
    imgsz: int = 640,
    out_max_edge: int = 640,
    codec: str = "mp4v",
    queue_size: int = 32,
    use_legacy_hud: bool = False,
    max_frames: int = 0,
) -> Dict:
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    save_video = mode == "record"
    tracker.reset()

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open input video: {video_path}")

    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    expected_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    recorder: Optional[AsyncVideoRecorder] = None
    out_video_path: Optional[Path] = None
    out_w, out_h = compute_even_dims(src_w, src_h, out_max_edge)
    if save_video:
        out_video_path = out_dir / f"{video_path.stem}_{run_label}.mp4"
        recorder = AsyncVideoRecorder(
            output_path=out_video_path,
            fps=src_fps,
            frame_size=(out_w, out_h),
            codec=codec,
            queue_size=queue_size,
        )

    proc = psutil.Process(os.getpid())
    cpu_count = os.cpu_count() or 1
    proc.cpu_percent(interval=None)
    psutil.cpu_percent(interval=None)

    sys_cpu_samples, proc_cpu_samples, rss_samples_mb = [], [], []
    decode_ms_list, pre_ms_list, infer_trk_ms_list, smooth_ms_list = [], [], [], []
    core_ms_list, decode_core_ms_list, render_ms_list, enqueue_ms_list = [], [], [], []

    class_det_counts: Dict[str, int] = defaultdict(int)
    unique_ids_by_class: Dict[str, set] = defaultdict(set)
    conf_sum = 0.0
    conf_count = 0
    total_obs = 0
    frames_with_dets = 0
    track_hist: Dict[int, List[Tuple[int, Tuple[int, int, int, int], str]]] = defaultdict(list)
    jitter_wh, accel_jitter = [], []
    class_flips = 0
    dup_iou_pairs = 0
    active_prev = set()
    last_seen: Dict[int, Tuple[Tuple[int, int, int, int], str]] = {}
    recently_lost: Dict[int, Tuple[int, Tuple[int, int, int, int], str]] = {}
    id_switch_suspects = 0

    frame_idx = 0
    t_wall0 = time.perf_counter()

    try:
        while True:
            td0 = time.perf_counter()
            ret, raw_frame = cap.read()
            td1 = time.perf_counter()
            if not ret or raw_frame is None:
                break

            frame_idx += 1
            timestamp = frame_idx / src_fps

            tp0 = time.perf_counter()
            proc_frame = resize_max_edge(raw_frame, imgsz)
            tp1 = time.perf_counter()

            tracked_objs: List[TrackedObject] = tracker.track(
                frame=proc_frame,
                frame_index=frame_idx,
                timestamp=timestamp,
                imgsz=imgsz,
            )

            dec_ms = (td1 - td0) * 1000.0
            pre_ms = (tp1 - tp0) * 1000.0
            inf_trk_ms = tracker.last_infer_track_ms
            sm_ms = tracker.last_smooth_ms
            core_ms = pre_ms + inf_trk_ms + sm_ms
            dec_core_ms = dec_ms + core_ms

            decode_ms_list.append(dec_ms)
            pre_ms_list.append(pre_ms)
            infer_trk_ms_list.append(inf_trk_ms)
            smooth_ms_list.append(sm_ms)
            core_ms_list.append(core_ms)
            decode_core_ms_list.append(dec_core_ms)

            if tracked_objs:
                frames_with_dets += 1

            cur_ids = {o.track_id for o in tracked_objs}
            for old_tid in active_prev - cur_ids:
                if old_tid in last_seen:
                    recently_lost[old_tid] = (frame_idx, last_seen[old_tid][0], last_seen[old_tid][1])

            for i_o in range(len(tracked_objs)):
                for j_o in range(i_o + 1, len(tracked_objs)):
                    if _bbox_iou(tracked_objs[i_o].bbox, tracked_objs[j_o].bbox) >= 0.55:
                        dup_iou_pairs += 1

            for obj in tracked_objs:
                class_det_counts[obj.class_name] += 1
                unique_ids_by_class[obj.class_name].add(obj.track_id)
                conf_sum += obj.confidence
                conf_count += 1
                total_obs += 1

                if obj.track_id not in track_hist and recently_lost:
                    best_iou = 0.0
                    for lf, lbox, lcls in recently_lost.values():
                        if frame_idx - lf <= 5 and lcls == obj.class_name:
                            best_iou = max(best_iou, _bbox_iou(obj.bbox, lbox))
                    if best_iou >= 0.40:
                        id_switch_suspects += 1

                lst = track_hist[obj.track_id]
                if lst:
                    pf, pbox, pcls = lst[-1]
                    if pcls != obj.class_name:
                        class_flips += 1
                    if frame_idx - pf == 1:
                        pw, ph = max(1, pbox[2] - pbox[0]), max(1, pbox[3] - pbox[1])
                        cw, ch = max(1, obj.bbox[2] - obj.bbox[0]), max(1, obj.bbox[3] - obj.bbox[1])
                        jitter_wh.append((abs(cw - pw) / pw + abs(ch - ph) / ph) * 50.0)
                    if len(lst) >= 2 and lst[-1][0] == frame_idx - 1 and lst[-2][0] == frame_idx - 2:
                        c0 = ((lst[-2][1][0] + lst[-2][1][2]) / 2.0, (lst[-2][1][1] + lst[-2][1][3]) / 2.0)
                        c1 = ((lst[-1][1][0] + lst[-1][1][2]) / 2.0, (lst[-1][1][1] + lst[-1][1][3]) / 2.0)
                        c2 = (obj.center_x, obj.center_y)
                        accel_jitter.append(math_hypot(c2[0] - 2 * c1[0] + c0[0], c2[1] - 2 * c1[1] + c0[1]))
                lst.append((frame_idx, obj.bbox, obj.class_name))
                last_seen[obj.track_id] = (obj.bbox, obj.class_name)

            for ltid in [k for k, v in recently_lost.items() if frame_idx - v[0] > 5]:
                del recently_lost[ltid]
            active_prev = cur_ids

            if recorder is not None:
                tr0 = time.perf_counter()
                if out_w == proc_frame.shape[1] and out_h == proc_frame.shape[0]:
                    disp_base = proc_frame
                else:
                    disp_base = cv2.resize(raw_frame, (out_w, out_h), interpolation=cv2.INTER_LINEAR)

                inst_fps = 1000.0 / dec_core_ms if dec_core_ms > 0 else 0.0
                if use_legacy_hud:
                    annotated = HUDVisualizer.render(
                        display_frame=disp_base,
                        detections=tracked_objs,
                        native_shape=proc_frame.shape[:2],
                        fps=inst_fps,
                        inference_ms=dec_core_ms,
                        model_name=tracker.detector.model_name,
                        device="cpu",
                        tracker_name="ByteTrack+EMA",
                        active_tracks=len(tracked_objs),
                    )
                else:
                    annotated = CompactHUDRenderer.render(
                        display_frame=disp_base,
                        detections=tracked_objs,
                        native_shape=proc_frame.shape[:2],
                        fps=inst_fps,
                        inference_ms=dec_core_ms,
                        model_name=tracker.detector.model_name,
                        device="cpu",
                        tracker_name="ByteTrack+EMA",
                        active_tracks=len(tracked_objs),
                    )
                tr1 = time.perf_counter()
                render_ms_list.append((tr1 - tr0) * 1000.0)

                te0 = time.perf_counter()
                recorder.write(annotated)
                enqueue_ms_list.append((time.perf_counter() - te0) * 1000.0)

            if frame_idx % 25 == 0:
                sys_cpu_samples.append(psutil.cpu_percent(interval=None))
                proc_cpu_samples.append(proc.cpu_percent(interval=None) / cpu_count)
                rss_samples_mb.append(proc.memory_info().rss / (1024.0 * 1024.0))

            if frame_idx % 250 == 0:
                avg_dc = sum(decode_core_ms_list) / len(decode_core_ms_list)
                elapsed_so_far = time.perf_counter() - t_wall0
                logger.info(
                    f"[{video_path.name}] {frame_idx}/{expected_total} | "
                    f"Decode+Core={avg_dc:.1f}ms ({1000.0/avg_dc:.1f} FPS) | "
                    f"WallFPS={frame_idx/elapsed_so_far:.1f}"
                )

            if max_frames > 0 and frame_idx >= max_frames:
                break
    finally:
        cap.release()
        rec_stats = recorder.close() if recorder is not None else None

    wall_time_s = time.perf_counter() - t_wall0
    sys_cpu_samples.append(psutil.cpu_percent(interval=None))
    proc_cpu_samples.append(proc.cpu_percent(interval=None) / cpu_count)
    rss_samples_mb.append(proc.memory_info().rss / (1024.0 * 1024.0))

    avg = lambda lst: (sum(lst) / len(lst)) if lst else 0.0
    dec_avg = avg(decode_ms_list)
    pre_avg = avg(pre_ms_list)
    inf_avg = avg(infer_trk_ms_list)
    sm_avg = avg(smooth_ms_list)
    core_avg = avg(core_ms_list)
    dc_avg = avg(decode_core_ms_list)
    ren_avg = avg(render_ms_list)
    wall_fps = frame_idx / wall_time_s if wall_time_s > 0 else 0.0
    full_rec_ms = (wall_time_s * 1000.0) / frame_idx if frame_idx > 0 else 0.0

    verified_frames, out_dims, out_mb = (0, (0, 0), 0.0)
    if out_video_path is not None:
        verified_frames, out_dims, out_mb = verify_recorded_video(out_video_path, frame_idx)

    trk_stats = tracker.get_track_statistics()
    dropout_gaps = 0
    short_lt5 = 0
    for lst in track_hist.values():
        if len(lst) < 5:
            short_lt5 += 1
        for k_i in range(1, len(lst)):
            if lst[k_i][0] - lst[k_i - 1][0] > 1:
                dropout_gaps += 1

    row = {
        "run_label": run_label,
        "mode": mode,
        "model": tracker.detector.model_name,
        "video_name": video_path.name,
        "source_resolution": f"{src_w}x{src_h}",
        "output_resolution": f"{out_dims[0]}x{out_dims[1]}" if save_video else "",
        "frames_processed": frame_idx,
        "verified_output_frames": verified_frames if save_video else "",
        "wall_time_s": round(wall_time_s, 2),
        "decode_ms": round(dec_avg, 2),
        "preprocess_ms": round(pre_avg, 2),
        "infer_track_ms": round(inf_avg, 2),
        "smooth_ms": round(sm_avg, 3),
        "core_vision_ms": round(core_avg, 2),
        "core_vision_fps": round(1000.0 / core_avg, 2) if core_avg > 0 else 0.0,
        "decode_plus_core_ms": round(dc_avg, 2),
        "decode_plus_core_fps": round(1000.0 / dc_avg, 2) if dc_avg > 0 else 0.0,
        "render_ms": round(ren_avg, 2),
        "async_encode_ms": round(rec_stats["avg_write_ms"], 2) if rec_stats else "",
        "backpressure_waits": rec_stats["backpressure_waits"] if rec_stats else "",
        "full_recording_ms": round(full_rec_ms, 2) if save_video else "",
        "full_recording_fps": round(wall_fps, 2) if save_video else "",
        "output_size_mb": round(out_mb, 2) if save_video else "",
        "sys_cpu_pct": round(avg(sys_cpu_samples), 1),
        "proc_cpu_pct": round(avg(proc_cpu_samples), 1),
        "peak_ram_mb": round(max(rss_samples_mb), 1),
        "total_obs": total_obs,
        "unique_tracks": trk_stats["total_unique_tracks"],
        "short_tracks_lt5": short_lt5,
        "jitter_wh_pct": round(avg(jitter_wh), 2),
        "accel_jitter_px": round(avg(accel_jitter), 2),
        "dropout_gaps": dropout_gaps,
        "id_switch_suspects": id_switch_suspects,
        "class_flips": class_flips,
        "duplicate_iou_pairs": dup_iou_pairs,
        "coasted_emissions": trk_stats.get("coasted_emissions", 0),
        "coasted_stale_ghost_boxes": trk_stats.get("coasted_stale_ghost_boxes", 0),
        "avg_confidence": round(conf_sum / conf_count, 3) if conf_count > 0 else 0.0,
        "person_obs": class_det_counts["person"],
        "car_obs": class_det_counts["car"],
        "motorcycle_obs": class_det_counts["motorcycle"],
        "truck_obs": class_det_counts["truck"],
        "person_unique_ids": len(unique_ids_by_class["person"]),
        "car_unique_ids": len(unique_ids_by_class["car"]),
        "motorcycle_unique_ids": len(unique_ids_by_class["motorcycle"]),
        "truck_unique_ids": len(unique_ids_by_class["truck"]),
        "output_video": str(out_video_path.relative_to(PROJECT_ROOT)).replace("\\", "/") if out_video_path else "",
    }
    logger.info(
        f"DONE {video_path.name} [{run_label}/{mode}]: "
        f"Core={row['core_vision_fps']:.2f} FPS | Decode+Core={row['decode_plus_core_fps']:.2f} FPS"
        + (f" | FullRec={row['full_recording_fps']:.2f} FPS ({verified_frames} frames, {out_mb:.2f} MB)" if save_video else "")
    )
    return row


def math_hypot(dx: float, dy: float) -> float:
    return float((dx * dx + dy * dy) ** 0.5)


def write_csv(rows: List[Dict], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    logger.info(f"Saved CSV: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 7 Final Smart Rider CPU Deployment Pipeline")
    parser.add_argument("--variant", choices=["int8", "fp32", "orig_pt"], default="int8", help="Preset model variant")
    parser.add_argument("--weights", type=str, default=None, help="Explicit model path override")
    parser.add_argument("--mode", choices=["core", "record"], default="record", help="core (--no-save) or record (async MP4)")
    parser.add_argument("--videos", nargs="+", default=ALL_VIDEOS, help="Videos in video/ to process")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--out-max-edge", type=int, default=640, help="Output video max edge (default 640 reuses proc frame)")
    parser.add_argument("--codec", type=str, default="mp4v")
    parser.add_argument("--queue-size", type=int, default=32)
    parser.add_argument("--legacy-hud", action="store_true", help="Use legacy HUDVisualizer instead of CompactHUDRenderer")
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--cv-threads", type=int, default=4)
    parser.add_argument("--torch-threads", type=int, default=6)
    parser.add_argument("--ort-threads", type=int, default=6)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--run-label", type=str, default=None)
    parser.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--csv-out", type=str, default=None)
    parser.add_argument("--append-csv", action="store_true")
    args = parser.parse_args()

    cv2.setNumThreads(args.cv_threads)
    torch.set_num_threads(args.torch_threads)

    weights_path = Path(args.weights) if args.weights else DEFAULT_MODELS[args.variant]
    if not weights_path.is_absolute():
        weights_path = PROJECT_ROOT / weights_path
    run_label = args.run_label or f"phase7_{args.variant}"

    tracker, load_ms = build_tracker(
        weights_path=weights_path,
        conf=args.conf,
        intra_op_threads=args.ort_threads,
    )
    warmup_pipeline(tracker, imgsz=args.imgsz, num_frames=3)

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir
    rows = []
    for vname in args.videos:
        vpath = Path(vname) if Path(vname).is_absolute() else (VIDEO_DIR / vname)
        row = process_video(
            video_path=vpath,
            tracker=tracker,
            mode=args.mode,
            out_dir=out_dir,
            run_label=run_label,
            imgsz=args.imgsz,
            out_max_edge=args.out_max_edge,
            codec=args.codec,
            queue_size=args.queue_size,
            use_legacy_hud=args.legacy_hud,
            max_frames=args.max_frames,
        )
        row["model_load_ms"] = round(load_ms, 2)
        row["model_size_mb"] = round(weights_path.stat().st_size / (1024.0 * 1024.0), 3)
        rows.append(row)

    if args.csv_out:
        csv_path = Path(args.csv_out)
        existing = []
        if args.append_csv and csv_path.exists():
            with open(csv_path, "r", encoding="utf-8") as f:
                existing = list(csv.DictReader(f))
        write_csv(existing + rows, csv_path)


if __name__ == "__main__":
    main()
