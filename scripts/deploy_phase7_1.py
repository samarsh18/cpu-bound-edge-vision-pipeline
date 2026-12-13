"""
Phase 7.1: 4K CPU-Optimized Edge Deployment Pipeline
(Pipelined PyAV Async Decoder + Fast ONNX Adapter + Phase 3.1 ByteTrack + Async MP4 Writer).

Key optimizations over Phase 7:
1. `AsyncVideoDecoder` (PyAV multi-threaded H.264 decode + direct libswscale scaling into
   bounded FIFO queue with blocking backpressure -> hides 4K H.264 decode behind inference).
2. `ONNXRuntimeDetector(..., allow_spinning=False, intra_op_threads=4)` with preallocated
   NCHW float32 letterbox buffer and zero-copy transposed `torchvision.ops.nms`.
3. `CompactHUDRenderer(..., copy_frame=False)` operating directly on freshly decoded
   owned frame buffers fed to `AsyncVideoRecorder` (`queue_size=32`, zero silent drops).
4. Balanced thread allocation (`av_threads=3`, `ort_threads=4`, `cv_threads=2`, `torch_threads=4`)
   to prevent core oversubscription and sustained thermal throttling across all 8 videos.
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
if str(PROJECT_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from deploy_phase7 import (
    ALL_VIDEOS,
    DEFAULT_MODELS,
    VIDEO_DIR,
    compute_even_dims,
    verify_recorded_video,
    warmup_pipeline,
    write_csv,
)
from vision.detector import ObjectDetector
from vision.onnx_adapter import COCO_ROAD_CLASSES, FOUR_CLASS_NAMES, ONNXRuntimeDetector
from vision.recorder import AsyncVideoDecoder, AsyncVideoRecorder, CompactHUDRenderer
from vision.tracker import ObjectTracker, TrackedObject, _bbox_iou

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("Phase7_1Deploy")

DEFAULT_OUT_DIR = PROJECT_ROOT / "output" / "phase7_1_optimized"


def build_phase7_1_tracker(
    weights_path: Path,
    conf: float = 0.35,
    smooth_alpha: float = 0.45,
    holdover: int = 2,
    intra_op_threads: int = 4,
    allow_spinning: bool = False,
) -> Tuple[ObjectTracker, float]:
    """Builds optimized CPU-only detector + unchanged Phase 3.1 ByteTrack tracker."""
    if weights_path.suffix.lower() == ".onnx":
        detector = ONNXRuntimeDetector(
            model_path=weights_path,
            conf_threshold=conf,
            iou_threshold=0.70,
            max_det=300,
            intra_op_threads=intra_op_threads,
            inter_op_threads=1,
            allow_spinning=allow_spinning,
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


def _percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=np.float64), pct))


def process_video_phase7_1(
    video_path: Path,
    tracker: ObjectTracker,
    mode: str,
    out_dir: Path,
    run_label: str,
    imgsz: int = 640,
    out_max_edge: int = 640,
    codec: str = "mp4v",
    decode_backend: str = "pyav",
    decode_queue_size: int = 8,
    encode_queue_size: int = 32,
    av_threads: int = 3,
    max_frames: int = 0,
) -> Dict:
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    save_video = mode == "record"
    tracker.reset()

    decoder = AsyncVideoDecoder(
        video_path=video_path,
        max_edge=imgsz,
        queue_size=decode_queue_size,
        av_threads=av_threads,
        backend=decode_backend,
        max_frames=max_frames,
    )
    src_w, src_h = decoder.src_size
    proc_w, proc_h = decoder.target_size
    src_fps = decoder.fps
    expected_total = decoder.expected_total_frames

    out_w, out_h = compute_even_dims(src_w, src_h, out_max_edge)
    out_video_path: Optional[Path] = None
    recorder: Optional[AsyncVideoRecorder] = None
    if save_video:
        out_video_path = out_dir / f"{video_path.stem}_{run_label}.mp4"
        recorder = AsyncVideoRecorder(
            output_path=out_video_path,
            fps=src_fps,
            frame_size=(out_w, out_h),
            codec=codec,
            queue_size=encode_queue_size,
        )

    proc = psutil.Process(os.getpid())
    cpu_count = os.cpu_count() or 1
    proc.cpu_percent(interval=None)
    psutil.cpu_percent(interval=None)

    sys_cpu_samples, proc_cpu_samples, rss_samples_mb = [], [], []
    infer_trk_ms_list, smooth_ms_list, core_ms_list = [], [], []
    q_wait_ms_list, render_ms_list, enqueue_ms_list, main_frame_ms_list = [], [], [], []

    class_det_counts: Dict[str, int] = defaultdict(int)
    unique_ids_by_class: Dict[str, set] = defaultdict(set)
    conf_sum = 0.0
    conf_count = 0
    total_obs = 0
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
            tf0 = time.perf_counter()
            wait_before = decoder.total_consumer_wait_ms
            ret, proc_frame = decoder.read()
            if not ret or proc_frame is None:
                break
            q_wait_ms = decoder.total_consumer_wait_ms - wait_before

            frame_idx += 1
            timestamp = frame_idx / src_fps

            tracked_objs: List[TrackedObject] = tracker.track(
                frame=proc_frame,
                frame_index=frame_idx,
                timestamp=timestamp,
                imgsz=imgsz,
            )

            inf_trk_ms = tracker.last_infer_track_ms
            sm_ms = tracker.last_smooth_ms
            core_ms = inf_trk_ms + sm_ms

            infer_trk_ms_list.append(inf_trk_ms)
            smooth_ms_list.append(sm_ms)
            core_ms_list.append(core_ms)
            q_wait_ms_list.append(q_wait_ms)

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
                        dx, dy = c2[0] - 2 * c1[0] + c0[0], c2[1] - 2 * c1[1] + c0[1]
                        accel_jitter.append(float((dx * dx + dy * dy) ** 0.5))
                lst.append((frame_idx, obj.bbox, obj.class_name))
                last_seen[obj.track_id] = (obj.bbox, obj.class_name)

            for ltid in [k for k, v in recently_lost.items() if frame_idx - v[0] > 5]:
                del recently_lost[ltid]
            active_prev = cur_ids

            if recorder is not None:
                tr0 = time.perf_counter()
                if out_w == proc_w and out_h == proc_h:
                    disp_base = proc_frame
                    copy_frame = False
                else:
                    disp_base = cv2.resize(proc_frame, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
                    copy_frame = True

                inst_fps = 1000.0 / max(core_ms + q_wait_ms, 0.1)
                annotated = CompactHUDRenderer.render(
                    display_frame=disp_base,
                    detections=tracked_objs,
                    native_shape=(proc_h, proc_w),
                    fps=inst_fps,
                    inference_ms=core_ms,
                    model_name=tracker.detector.model_name,
                    device="cpu",
                    tracker_name="ByteTrack+EMA",
                    active_tracks=len(tracked_objs),
                    copy_frame=copy_frame,
                )
                tr1 = time.perf_counter()
                render_ms_list.append((tr1 - tr0) * 1000.0)

                te0 = time.perf_counter()
                recorder.write(annotated)
                enqueue_ms_list.append((time.perf_counter() - te0) * 1000.0)

            main_frame_ms_list.append((time.perf_counter() - tf0) * 1000.0)

            if frame_idx % 25 == 0:
                sys_cpu_samples.append(psutil.cpu_percent(interval=None))
                proc_cpu_samples.append(proc.cpu_percent(interval=None) / cpu_count)
                rss_samples_mb.append(proc.memory_info().rss / (1024.0 * 1024.0))

            if frame_idx % 250 == 0:
                elapsed_so_far = time.perf_counter() - t_wall0
                logger.info(
                    f"[{video_path.name}] {frame_idx}/{expected_total} | "
                    f"Core={1000.0/(sum(core_ms_list)/len(core_ms_list)):.1f} FPS | "
                    f"WallFPS={frame_idx/elapsed_so_far:.2f}"
                )
    finally:
        dec_stats = decoder.close()
        rec_stats = recorder.close() if recorder is not None else None

    wall_time_s = time.perf_counter() - t_wall0
    sys_cpu_samples.append(psutil.cpu_percent(interval=None))
    proc_cpu_samples.append(proc.cpu_percent(interval=None) / cpu_count)
    rss_samples_mb.append(proc.memory_info().rss / (1024.0 * 1024.0))

    avg = lambda lst: (sum(lst) / len(lst)) if lst else 0.0
    core_avg = avg(core_ms_list)
    q_wait_avg = avg(q_wait_ms_list)
    wall_fps = frame_idx / wall_time_s if wall_time_s > 0 else 0.0
    avg_frame_ms = (wall_time_s * 1000.0) / frame_idx if frame_idx > 0 else 0.0
    p95_frame_ms = _percentile(main_frame_ms_list, 95.0)

    verified_frames, out_dims, out_mb = (0, (0, 0), 0.0)
    frames_submitted = rec_stats["frames_submitted"] if rec_stats else 0
    frames_written = rec_stats["frames_written"] if rec_stats else 0
    if out_video_path is not None:
        verified_frames, out_dims, out_mb = verify_recorded_video(out_video_path, frame_idx)
        dropped_frames = (
            max(0, dec_stats["frames_decoded"] - frame_idx)
            + max(0, frame_idx - frames_submitted)
            + max(0, frames_submitted - frames_written)
            + max(0, frames_written - verified_frames)
        )
    else:
        dropped_frames = max(0, dec_stats["frames_decoded"] - frame_idx)

    trk_stats = tracker.get_track_statistics()
    short_lt5 = sum(1 for lst in track_hist.values() if len(lst) < 5)
    dropout_gaps = sum(
        1
        for lst in track_hist.values()
        for k_i in range(1, len(lst))
        if lst[k_i][0] - lst[k_i - 1][0] > 1
    )

    row = {
        "run_label": run_label,
        "mode": mode,
        "decoder_backend": dec_stats["backend"],
        "model": tracker.detector.model_name,
        "video_name": video_path.name,
        "source_resolution": f"{src_w}x{src_h}",
        "proc_resolution": f"{proc_w}x{proc_h}",
        "output_resolution": f"{out_dims[0]}x{out_dims[1]}" if save_video else "",
        "frames_decoded": dec_stats["frames_decoded"],
        "frames_processed": frame_idx,
        "frames_submitted": frames_submitted if save_video else "",
        "frames_written": frames_written if save_video else "",
        "verified_output_frames": verified_frames if save_video else "",
        "dropped_frames": dropped_frames,
        "wall_time_s": round(wall_time_s, 2),
        "avg_decode_scale_ms": round(dec_stats["avg_decode_ms"], 2),
        "decode_queue_wait_ms": round(q_wait_avg, 3),
        "decode_backpressure_waits": dec_stats["backpressure_waits"],
        "infer_track_ms": round(avg(infer_trk_ms_list), 2),
        "smooth_ms": round(avg(smooth_ms_list), 3),
        "core_vision_ms": round(core_avg, 2),
        "core_vision_fps": round(1000.0 / core_avg, 2) if core_avg > 0 else 0.0,
        "decode_plus_core_fps": round(wall_fps, 2) if mode == "core" else "",
        "render_ms": round(avg(render_ms_list), 2) if save_video else "",
        "enqueue_ms": round(avg(enqueue_ms_list), 3) if save_video else "",
        "async_encode_ms": round(rec_stats["avg_write_ms"], 2) if rec_stats else "",
        "encode_backpressure_waits": rec_stats["backpressure_waits"] if rec_stats else "",
        "avg_frame_ms": round(avg_frame_ms, 2),
        "p95_frame_ms": round(p95_frame_ms, 2),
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
        "avg_confidence": round(conf_sum / conf_count, 3) if conf_count > 0 else 0.0,
        "person_obs": class_det_counts["person"],
        "car_obs": class_det_counts["car"],
        "motorcycle_obs": class_det_counts["motorcycle"],
        "truck_obs": class_det_counts["truck"],
        "output_video": (
            str(out_video_path.relative_to(PROJECT_ROOT)).replace("\\", "/")
            if out_video_path and out_video_path.is_relative_to(PROJECT_ROOT)
            else (str(out_video_path).replace("\\", "/") if out_video_path else "")
        ),
    }
    if mode == "core":
        logger.info(
            f"DONE {video_path.name} [{run_label}/core]: "
            f"Core={row['core_vision_fps']:.2f} FPS | Decode+Core(Wall)={wall_fps:.2f} FPS | "
            f"P95={p95_frame_ms:.1f}ms | dropped={dropped_frames}"
        )
    else:
        logger.info(
            f"DONE {video_path.name} [{run_label}/record]: "
            f"Core={row['core_vision_fps']:.2f} FPS | FullRec={wall_fps:.2f} FPS | "
            f"P95={p95_frame_ms:.1f}ms | frames={verified_frames}/{frame_idx} | dropped={dropped_frames}"
        )
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 7.1 Optimized CPU Deployment Pipeline")
    parser.add_argument("--variant", choices=["int8", "fp32", "orig_pt"], default="int8")
    parser.add_argument("--weights", type=str, default=None)
    parser.add_argument("--mode", choices=["core", "record", "both"], default="both")
    parser.add_argument("--videos", nargs="+", default=ALL_VIDEOS)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--out-max-edge", type=int, default=640)
    parser.add_argument("--codec", type=str, default="mp4v")
    parser.add_argument("--decoder", choices=["pyav", "cv2"], default="pyav")
    parser.add_argument("--decode-queue-size", type=int, default=8)
    parser.add_argument("--encode-queue-size", type=int, default=32)
    parser.add_argument("--av-threads", type=int, default=3)
    parser.add_argument("--ort-threads", type=int, default=4)
    parser.add_argument("--cv-threads", type=int, default=2)
    parser.add_argument("--torch-threads", type=int, default=4)
    parser.add_argument("--allow-spinning", action="store_true")
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--run-label", type=str, default="phase7_1_int8")
    parser.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--csv-out", type=str, default=None)
    args = parser.parse_args()

    cv2.setNumThreads(args.cv_threads)
    torch.set_num_threads(args.torch_threads)

    weights_path = Path(args.weights) if args.weights else DEFAULT_MODELS[args.variant]
    if not weights_path.is_absolute():
        weights_path = PROJECT_ROOT / weights_path

    tracker, load_ms = build_phase7_1_tracker(
        weights_path=weights_path,
        conf=args.conf,
        intra_op_threads=args.ort_threads,
        allow_spinning=args.allow_spinning,
    )
    warmup_pipeline(tracker, imgsz=args.imgsz, num_frames=3)

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir

    modes = ["core", "record"] if args.mode == "both" else [args.mode]
    rows = []
    for vname in args.videos:
        vpath = Path(vname) if Path(vname).is_absolute() else (VIDEO_DIR / vname)
        for m in modes:
            row = process_video_phase7_1(
                video_path=vpath,
                tracker=tracker,
                mode=m,
                out_dir=out_dir,
                run_label=args.run_label,
                imgsz=args.imgsz,
                out_max_edge=args.out_max_edge,
                codec=args.codec,
                decode_backend=args.decoder,
                decode_queue_size=args.decode_queue_size,
                encode_queue_size=args.encode_queue_size,
                av_threads=args.av_threads,
                max_frames=args.max_frames,
            )
            row["model_load_ms"] = round(load_ms, 2)
            row["model_size_mb"] = round(weights_path.stat().st_size / (1024.0 * 1024.0), 3)
            rows.append(row)

    if args.csv_out:
        write_csv(rows, Path(args.csv_out))


if __name__ == "__main__":
    main()
