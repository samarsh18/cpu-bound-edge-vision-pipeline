"""
Real-Time CPU-Only Video Inference Pipeline (Phase 3 Optimized)

Reuses:
- `src/vision/detector.py`: `ObjectDetector`, `HUDVisualizer`
- `src/vision/tracker.py`: `ObjectTracker`, `TemporalTrackSmoother`

Phase 3 Optimizations & Instrumentation:
- Single-pass OpenCV frame downscaling (`max_edge == imgsz` by default) to eliminate
  redundant 4K/1080p resizing inside Ultralytics on CPU.
- Tuned CPU threading (`cv2.setNumThreads`, `torch.set_num_threads`) to minimize
  hyperthreading contention on multi-core CPUs.
- Refined `TemporalTrackSmoother` (`holdover_frames=2`, `min_confirm_age=3`,
  boundary-exit guard, and confidence floor) to suppress stale ghost detections.
- Separate stage-level timing:
  1. `decode_ms`: CPU video decoding (`cv2.VideoCapture.read`)
  2. `preprocess_ms`: single-pass `cv2.resize`
  3. `infer_track_ms`: YOLO26n CPU inference + ByteTrack association
  4. `smooth_ms`: `TemporalTrackSmoother` update
  5. `render_ms`: `HUDVisualizer.render` (only when saving annotated video)
  6. `encode_ms`: `cv2.VideoWriter.write` (only when saving annotated video)
"""

import argparse
import csv
import logging
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import psutil
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vision.detector import HUDVisualizer, ObjectDetector
from vision.tracker import ObjectTracker, TrackedObject, _bbox_iou

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("VideoInferencePipeline")

VIDEO_DIR = PROJECT_ROOT / "video"
OUTPUT_VIDEO_DIR = PROJECT_ROOT / "output" / "annotated_videos"
REPORTS_DIR = PROJECT_ROOT / "reports"
DEFAULT_RESULTS_CSV = REPORTS_DIR / "PHASE3_CPU_BENCHMARK.csv"

PIPELINE_TARGET_CLASSES: Dict[int, str] = {
    0: "person",
    2: "car",
    3: "motorcycle",
    7: "truck",
}

FOUR_CLASS_TARGET_CLASSES: Dict[int, str] = {
    0: "person",
    1: "car",
    2: "motorcycle",
    3: "truck",
}

DEFAULT_VIDEOS = [f"video{i}.mp4" for i in range(1, 9)]


def resize_max_edge(frame: np.ndarray, max_edge: int) -> np.ndarray:
    """Downscales frame so longest side <= max_edge using even dimensions."""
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


def warmup_cpu_pipeline(tracker: ObjectTracker, imgsz: int, num_frames: int = 3) -> None:
    """Executes short CPU warmup so allocator/graph caches stabilize before timing."""
    logger.info(f"Running CPU warmup ({num_frames} frames @ imgsz={imgsz})...")
    dummy = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
    for idx in range(num_frames):
        tracker.track(dummy, frame_index=idx, timestamp=0.0, imgsz=imgsz)
    tracker.reset()


def process_single_video(
    video_path: Path,
    tracker: ObjectTracker,
    output_dir: Path,
    imgsz: int = 640,
    infer_max_edge: int = 640,
    out_max_edge: int = 1280,
    save_video: bool = True,
    max_frames: int = 0,
    show_gui: bool = False,
    run_label: str = "optimized",
) -> Dict:
    """Streams one video through decode -> preprocess -> infer+track -> smooth (+ optional render/encode)."""
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    tracker.reset()
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    expected_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    writer = None
    out_video_path = None
    out_w, out_h = src_w, src_h
    if save_video:
        if out_max_edge > 0 and max(src_w, src_h) > out_max_edge:
            scale = out_max_edge / float(max(src_w, src_h))
            out_w = max(2, int(round(src_w * scale)) & ~1)
            out_h = max(2, int(round(src_h * scale)) & ~1)
        output_dir.mkdir(parents=True, exist_ok=True)
        out_video_path = output_dir / f"{video_path.stem}_{run_label}.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_video_path), fourcc, src_fps, (out_w, out_h))
        if not writer.isOpened():
            cap.release()
            raise RuntimeError(f"Failed to open VideoWriter: {out_video_path}")

    proc = psutil.Process(os.getpid())
    cpu_count = os.cpu_count() or 1
    proc.cpu_percent(interval=None)
    psutil.cpu_percent(interval=None)

    sys_cpu_samples: List[float] = []
    proc_cpu_samples: List[float] = []
    rss_samples_mb: List[float] = []

    decode_ms_list: List[float] = []
    preprocess_ms_list: List[float] = []
    infer_track_ms_list: List[float] = []
    smooth_ms_list: List[float] = []
    render_ms_list: List[float] = []
    encode_ms_list: List[float] = []
    decode_plus_infer_ms_list: List[float] = []
    core_infer_ms_list: List[float] = []
    full_io_ms_list: List[float] = []

    class_det_counts: Dict[str, int] = defaultdict(int)
    unique_ids_by_class: Dict[str, set] = defaultdict(set)
    conf_sum = 0.0
    conf_count = 0
    total_track_observations = 0
    frames_with_detections = 0

    # Diagnostic flicker / stability proxies
    track_history_diag: Dict[int, List[Tuple[int, Tuple[int, int, int, int], str]]] = defaultdict(list)
    jitter_wh_deltas: List[float] = []
    accel_jitter_list: List[float] = []
    class_flips = 0
    duplicate_iou_pairs = 0
    active_prev_ids = set()
    last_seen_diag: Dict[int, Tuple[Tuple[int, int, int, int], str]] = {}
    recently_lost: Dict[int, Tuple[int, Tuple[int, int, int, int], str]] = {}
    id_switch_suspects = 0

    frame_idx = 0
    t_video_start = time.perf_counter()

    try:
        while True:
            t_loop_start = time.perf_counter()

            # 1. Decode
            t_dec0 = time.perf_counter()
            ret, raw_frame = cap.read()
            t_dec1 = time.perf_counter()
            if not ret or raw_frame is None:
                break

            frame_idx += 1
            timestamp = frame_idx / src_fps

            # 2. Preprocess (single-pass resize)
            t_pre0 = time.perf_counter()
            proc_frame = resize_max_edge(raw_frame, infer_max_edge)
            t_pre1 = time.perf_counter()

            # 3 & 4. YOLO CPU inference + ByteTrack + TemporalTrackSmoother
            tracked_objs: List[TrackedObject] = tracker.track(
                frame=proc_frame,
                frame_index=frame_idx,
                timestamp=timestamp,
                imgsz=imgsz,
            )

            dec_ms = (t_dec1 - t_dec0) * 1000.0
            pre_ms = (t_pre1 - t_pre0) * 1000.0
            inf_trk_ms = tracker.last_infer_track_ms
            sm_ms = tracker.last_smooth_ms
            core_ms = pre_ms + inf_trk_ms + sm_ms
            active_ms = dec_ms + core_ms

            decode_ms_list.append(dec_ms)
            preprocess_ms_list.append(pre_ms)
            infer_track_ms_list.append(inf_trk_ms)
            smooth_ms_list.append(sm_ms)
            core_infer_ms_list.append(core_ms)
            decode_plus_infer_ms_list.append(active_ms)

            if tracked_objs:
                frames_with_detections += 1

            cur_ids = {o.track_id for o in tracked_objs}
            for old_tid in active_prev_ids - cur_ids:
                if old_tid in last_seen_diag:
                    recently_lost[old_tid] = (frame_idx, last_seen_diag[old_tid][0], last_seen_diag[old_tid][1])

            for i_o in range(len(tracked_objs)):
                for j_o in range(i_o + 1, len(tracked_objs)):
                    if _bbox_iou(tracked_objs[i_o].bbox, tracked_objs[j_o].bbox) >= 0.55:
                        duplicate_iou_pairs += 1

            for obj in tracked_objs:
                class_det_counts[obj.class_name] += 1
                unique_ids_by_class[obj.class_name].add(obj.track_id)
                conf_sum += obj.confidence
                conf_count += 1
                total_track_observations += 1

                if obj.track_id not in track_history_diag and recently_lost:
                    best_iou = 0.0
                    for lf, lbox, lcls in recently_lost.values():
                        if frame_idx - lf <= 5 and lcls == obj.class_name:
                            iou = _bbox_iou(obj.bbox, lbox)
                            if iou > best_iou:
                                best_iou = iou
                    if best_iou >= 0.40:
                        id_switch_suspects += 1

                lst = track_history_diag[obj.track_id]
                if lst:
                    pf, pbox, pcls = lst[-1]
                    if pcls != obj.class_name:
                        class_flips += 1
                    if frame_idx - pf == 1:
                        pw = max(1, pbox[2] - pbox[0])
                        ph = max(1, pbox[3] - pbox[1])
                        cw = max(1, obj.bbox[2] - obj.bbox[0])
                        ch = max(1, obj.bbox[3] - obj.bbox[1])
                        jitter_wh_deltas.append((abs(cw - pw) / pw + abs(ch - ph) / ph) * 50.0)
                    if len(lst) >= 2 and lst[-1][0] == frame_idx - 1 and lst[-2][0] == frame_idx - 2:
                        c0 = ((lst[-2][1][0] + lst[-2][1][2]) / 2.0, (lst[-2][1][1] + lst[-2][1][3]) / 2.0)
                        c1 = ((lst[-1][1][0] + lst[-1][1][2]) / 2.0, (lst[-1][1][1] + lst[-1][1][3]) / 2.0)
                        c2 = (obj.center_x, obj.center_y)
                        accel_jitter_list.append(math.hypot((c2[0] - c1[0]) - (c1[0] - c0[0]), (c2[1] - c1[1]) - (c1[1] - c0[1])))

                lst.append((frame_idx, obj.bbox, obj.class_name))
                last_seen_diag[obj.track_id] = (obj.bbox, obj.class_name)

            for ltid in [k for k, v in recently_lost.items() if frame_idx - v[0] > 5]:
                del recently_lost[ltid]
            active_prev_ids = cur_ids

            # 5 & 6. Optional Rendering & Encoding (measured separately)
            if writer is not None or show_gui:
                t_ren0 = time.perf_counter()
                disp_base = resize_max_edge(raw_frame, out_max_edge)
                inst_fps = 1000.0 / active_ms if active_ms > 0 else 0.0
                annotated = HUDVisualizer.render(
                    display_frame=disp_base,
                    detections=tracked_objs,
                    native_shape=proc_frame.shape[:2],
                    fps=inst_fps,
                    inference_ms=active_ms,
                    model_name=tracker.detector.model_name,
                    device="cpu",
                    tracker_name="ByteTrack+EMA",
                    active_tracks=len(tracked_objs),
                )
                t_ren1 = time.perf_counter()
                render_ms_list.append((t_ren1 - t_ren0) * 1000.0)

                if writer is not None:
                    t_enc0 = time.perf_counter()
                    writer.write(annotated)
                    t_enc1 = time.perf_counter()
                    encode_ms_list.append((t_enc1 - t_enc0) * 1000.0)

                if show_gui:
                    cv2.imshow("Smart Rider CPU Inference", annotated)
                    if (cv2.waitKey(1) & 0xFF) in (ord("q"), ord("Q"), 27):
                        logger.info("Interrupted by user keypress.")
                        break

            full_io_ms_list.append((time.perf_counter() - t_loop_start) * 1000.0)

            if frame_idx % 25 == 0:
                sys_cpu_samples.append(psutil.cpu_percent(interval=None))
                proc_cpu_samples.append(proc.cpu_percent(interval=None) / cpu_count)
                rss_samples_mb.append(proc.memory_info().rss / (1024.0 * 1024.0))

            if frame_idx % 250 == 0:
                avg_act = sum(decode_plus_infer_ms_list) / len(decode_plus_infer_ms_list)
                logger.info(
                    f"[{video_path.name} @ {imgsz}] Frame {frame_idx}/{expected_frames} | "
                    f"Decode+Infer: {avg_act:.1f}ms ({1000.0/avg_act:.1f} FPS)"
                )

            if max_frames > 0 and frame_idx >= max_frames:
                break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if show_gui:
            cv2.destroyAllWindows()

    sys_cpu_samples.append(psutil.cpu_percent(interval=None))
    proc_cpu_samples.append(proc.cpu_percent(interval=None) / cpu_count)
    rss_samples_mb.append(proc.memory_info().rss / (1024.0 * 1024.0))

    wall_time_s = time.perf_counter() - t_video_start
    avg = lambda lst: (sum(lst) / len(lst)) if lst else 0.0

    dec_avg = avg(decode_ms_list)
    pre_avg = avg(preprocess_ms_list)
    inf_trk_avg = avg(infer_track_ms_list)
    sm_avg = avg(smooth_ms_list)
    core_avg = avg(core_infer_ms_list)
    active_avg = avg(decode_plus_infer_ms_list)
    active_p95 = float(np.percentile(decode_plus_infer_ms_list, 95)) if decode_plus_infer_ms_list else 0.0
    ren_avg = avg(render_ms_list)
    enc_avg = avg(encode_ms_list)
    full_avg = avg(full_io_ms_list)

    trk_stats = tracker.get_track_statistics()
    dropout_gaps_diag = 0
    short_tracks_lt5 = 0
    for lst in track_history_diag.values():
        if len(lst) < 5:
            short_tracks_lt5 += 1
        for k_i in range(1, len(lst)):
            if lst[k_i][0] - lst[k_i - 1][0] > 1:
                dropout_gaps_diag += 1

    row = {
        "run_label": run_label,
        "video_name": video_path.name,
        "source_resolution": f"{src_w}x{src_h}",
        "imgsz": imgsz,
        "infer_max_edge": infer_max_edge,
        "save_video": save_video,
        "frames_processed": frame_idx,
        "wall_time_s": round(wall_time_s, 2),
        "decode_avg_ms": round(dec_avg, 2),
        "preprocess_avg_ms": round(pre_avg, 2),
        "infer_track_avg_ms": round(inf_trk_avg, 2),
        "smooth_avg_ms": round(sm_avg, 3),
        "core_infer_avg_ms": round(core_avg, 2),
        "core_infer_fps": round(1000.0 / core_avg, 2) if core_avg > 0 else 0.0,
        "decode_plus_infer_avg_ms": round(active_avg, 2),
        "decode_plus_infer_p95_ms": round(active_p95, 2),
        "decode_plus_infer_fps": round(1000.0 / active_avg, 2) if active_avg > 0 else 0.0,
        "render_avg_ms": round(ren_avg, 2),
        "encode_avg_ms": round(enc_avg, 2),
        "full_io_avg_ms": round(full_avg, 2),
        "full_io_fps": round(1000.0 / full_avg, 2) if full_avg > 0 else 0.0,
        "sys_cpu_pct": round(avg(sys_cpu_samples), 1),
        "proc_cpu_pct": round(avg(proc_cpu_samples), 1),
        "peak_ram_mb": round(max(rss_samples_mb) if rss_samples_mb else 0.0, 1),
        "total_track_observations": total_track_observations,
        "total_unique_tracks": trk_stats["total_unique_tracks"],
        "short_tracks_lt5": short_tracks_lt5,
        "jitter_wh_pct": round(avg(jitter_wh_deltas), 2),
        "accel_jitter_px": round(avg(accel_jitter_list), 2),
        "dropout_gaps": dropout_gaps_diag,
        "id_switch_suspects": id_switch_suspects,
        "class_flips": class_flips,
        "duplicate_iou_pairs": duplicate_iou_pairs,
        "coasted_emissions": trk_stats.get("coasted_emissions", 0),
        "coasted_recovered_boxes": trk_stats.get("coasted_recovered_boxes", 0),
        "coasted_stale_ghost_boxes": trk_stats.get("coasted_stale_ghost_boxes", 0),
        "dropouts_recovered": trk_stats.get("dropouts_recovered", 0),
        "edge_exit_suppressed": trk_stats.get("edge_exit_suppressed", 0),
        "low_conf_recovered_obs": trk_stats.get("low_conf_recovered_obs", 0),
        "low_conf_unverified_filtered": trk_stats.get("low_conf_unverified_filtered", 0),
        "duplicate_coasted_suppressed": trk_stats.get("duplicate_coasted_suppressed", 0),
        "duplicate_observed_suppressed": trk_stats.get("duplicate_observed_suppressed", 0),
        "class_switches_suppressed": trk_stats.get("class_switches_suppressed", 0),
        "avg_confidence": round(conf_sum / conf_count, 3) if conf_count > 0 else 0.0,
        "frames_with_detections": frames_with_detections,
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
        f"DONE {video_path.name} [{run_label} imgsz={imgsz} save={save_video}]: "
        f"Decode+Infer={active_avg:.2f}ms ({row['decode_plus_infer_fps']:.2f} FPS) | "
        f"Core={core_avg:.2f}ms ({row['core_infer_fps']:.2f} FPS) | "
        f"Coast={row['coasted_emissions']} (RecBox={row['coasted_recovered_boxes']}, Ghost={row['coasted_stale_ghost_boxes']})"
    )
    return row


def write_results_csv(rows: List[Dict], csv_path: Path) -> None:
    if not rows:
        return
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    logger.info(f"Wrote CSV metrics: {csv_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3 Optimized CPU-Only Video Inference Pipeline")
    parser.add_argument("--videos", nargs="+", default=DEFAULT_VIDEOS, help="Videos in video/ to process")
    parser.add_argument("--weights", type=str, default="yolo26n.pt", help="Model filename in models/ or checkpoint path")
    parser.add_argument("--imgsz", type=int, default=640, help="YOLO CPU inference size (default: 640)")
    parser.add_argument("--infer-max-edge", type=int, default=0, help="Max edge before YOLO (0 = match imgsz)")
    parser.add_argument("--out-max-edge", type=int, default=1280, help="Max edge for annotated output video")
    parser.add_argument("--conf", type=float, default=0.35, help="Detection confidence threshold")
    parser.add_argument("--smooth-alpha", type=float, default=0.45, help="EMA smoothing alpha")
    parser.add_argument("--holdover", type=int, default=2, help="Max holdover grace frames (default: 2)")
    parser.add_argument("--cv-threads", type=int, default=4, help="OpenCV CPU threads (default: 4)")
    parser.add_argument("--torch-threads", type=int, default=6, help="PyTorch intra-op CPU threads (default: 6)")
    parser.add_argument("--no-save", action="store_true", help="Disable annotated video rendering/MP4 writing")
    parser.add_argument("--max-frames", type=int, default=0, help="Optional frame limit per video (0 = full video)")
    parser.add_argument("--show", action="store_true", help="Display live OpenCV window")
    parser.add_argument("--no-low-conf-recovery", action="store_true", help="Disable ByteTrack [0.10..conf] recovery")
    parser.add_argument("--no-adaptive", action="store_true", help="Disable adaptive EMA smoothing")
    parser.add_argument("--run-label", type=str, default="phase3_1", help="Run label tag in CSV and filename")
    parser.add_argument("--csv-out", type=str, default=str(DEFAULT_RESULTS_CSV), help="Output CSV path")
    parser.add_argument("--append-csv", action="store_true", help="Append/update rows into existing CSV")
    args = parser.parse_args()

    cv2.setNumThreads(args.cv_threads)
    torch.set_num_threads(args.torch_threads)
    logger.info(f"CPU Threads configured: cv2={cv2.getNumThreads()}, torch={torch.get_num_threads()}")

    infer_max_edge = args.infer_max_edge if args.infer_max_edge > 0 else args.imgsz

    detector = ObjectDetector(
        model_name=args.weights,
        device="cpu",
        conf_threshold=args.conf,
        target_classes=PIPELINE_TARGET_CLASSES,
    )
    if len(getattr(detector.model, "names", {})) == 4:
        detector.target_classes = FOUR_CLASS_TARGET_CLASSES
        logger.info(f"Detected 4-class model ({args.weights}); using target_classes={FOUR_CLASS_TARGET_CLASSES}")
    tracker = ObjectTracker(
        detector=detector,
        tracker_type="bytetrack.yaml",
        max_history=30,
        max_lost_frames=30,
        smooth_alpha=args.smooth_alpha,
        holdover_frames=args.holdover,
        low_conf_recovery=not args.no_low_conf_recovery,
    )
    if tracker.smoother is not None and args.no_adaptive:
        tracker.smoother.adaptive_smoothing = False

    warmup_cpu_pipeline(tracker, imgsz=args.imgsz, num_frames=3)

    csv_path = Path(args.csv_out)
    existing_rows: List[Dict] = []
    if args.append_csv and csv_path.exists():
        with open(csv_path, "r", encoding="utf-8") as f:
            existing_rows = list(csv.DictReader(f))

    new_rows: List[Dict] = []
    for vname in args.videos:
        vpath = Path(vname) if Path(vname).is_absolute() else (VIDEO_DIR / vname)
        row = process_single_video(
            video_path=vpath,
            tracker=tracker,
            output_dir=OUTPUT_VIDEO_DIR,
            imgsz=args.imgsz,
            infer_max_edge=infer_max_edge,
            out_max_edge=args.out_max_edge,
            save_video=not args.no_save,
            max_frames=args.max_frames,
            show_gui=args.show,
            run_label=args.run_label,
        )
        new_rows.append(row)

    if args.append_csv and existing_rows:
        merged = {(r["run_label"], r["video_name"], str(r["imgsz"]), str(r["save_video"])): r for r in existing_rows}
        for r in new_rows:
            merged[(r["run_label"], r["video_name"], str(r["imgsz"]), str(r["save_video"]))] = r
        write_results_csv(list(merged.values()), csv_path)
    else:
        write_results_csv(new_rows, csv_path)


if __name__ == "__main__":
    main()
