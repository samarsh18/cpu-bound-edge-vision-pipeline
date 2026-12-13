"""
Rider-Centric Intelligent HMI - Multi-Object Tracking Module (Milestone 3)

This module implements persistent multi-object tracking for traffic assistance,
associating objects across consecutive video frames to establish stable track IDs.

Tracker Selection:
- Selected Tracker: ByteTrack (bytetrack.yaml via Ultralytics)
- Rationale: ByteTrack associates high- and low-confidence detection boxes using
  Kalman filter motion estimation and Hungarian matching without requiring a heavy
  appearance Re-ID model. This keeps tracking latency under 1.5ms per frame on the
  NVIDIA RTX 2050, maintaining real-time 30 FPS capability at native 4K / imgsz=1280.
- BoT-SORT was evaluated but deferred as its Camera Motion Compensation (CMC) and
  appearance extraction introduce 15-30ms overhead per frame on high-resolution streams.
"""

import logging
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np
import torch

from vision.detector import TARGET_CLASSES, Detection, ObjectDetector

logger = logging.getLogger("ObjectTracker")


@dataclass
class TrackedObject:
    """
    Represents a single persistently tracked road user across consecutive frames.

    Attributes:
        track_id (int): Unique persistent identifier across frames.
        class_id (int): COCO target class identifier.
        class_name (str): Label of target class (car, motorcycle, person, etc.).
        confidence (float): Bounding box detection confidence score.
        bbox (Tuple[int, int, int, int]): Native frame pixel coordinates (x1, y1, x2, y2).
        center_x (float): Horizontal center coordinate in native pixels.
        center_y (float): Vertical center coordinate in native pixels.
        frame_index (int): Video frame index when this state was observed.
        timestamp (float): Video or wall-clock timestamp in seconds.
        track_age (int): Number of consecutive frames this track has been active.
        last_seen (int): Most recent frame index where detection occurred.
        history (List[Tuple[float, float]]): Trajectory center points for motion modeling.
    """
    track_id: int
    class_id: int
    class_name: str
    confidence: float
    bbox: Tuple[int, int, int, int]
    center_x: float
    center_y: float
    frame_index: int
    timestamp: float
    track_age: int
    last_seen: int
    history: List[Tuple[float, float]] = field(default_factory=list)
    is_coasted: bool = False
    is_low_conf_recovered: bool = False


_VEHICLE_CLASSES = {"car", "truck", "bus", "motorcycle"}


def _bbox_iou(b1: Tuple[int, int, int, int], b2: Tuple[int, int, int, int]) -> float:
    x1 = max(b1[0], b2[0])
    y1 = max(b1[1], b2[1])
    x2 = min(b1[2], b2[2])
    y2 = min(b1[3], b2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter <= 0:
        return 0.0
    a1 = max(0, b1[2] - b1[0]) * max(0, b1[3] - b1[1])
    a2 = max(0, b2[2] - b2[0]) * max(0, b2[3] - b2[1])
    union = a1 + a2 - inter
    return float(inter / union) if union > 0 else 0.0


def _same_supercategory(cls_a: str, cls_b: str) -> bool:
    if cls_a == cls_b:
        return True
    return cls_a in _VEHICLE_CLASSES and cls_b in _VEHICLE_CLASSES


class TemporalTrackSmoother:
    """
    Applies velocity/confidence-adaptive EMA coordinate smoothing,
    confidence-weighted class hysteresis, conservative duplicate-track
    reconciliation, and bounded occlusion holdover (coasting).
    """

    def __init__(
        self,
        smooth_alpha: float = 0.45,
        holdover_frames: int = 2,
        min_confirm_age: int = 3,
        class_vote_window: int = 5,
        min_coast_conf: float = 0.25,
        edge_exit_margin: float = 0.02,
        adaptive_smoothing: bool = True,
        alpha_min: float = 0.32,
        alpha_max: float = 0.96,
        class_hysteresis_margin: float = 1.25,
        class_switch_streak: int = 2,
        duplicate_iou_thresh: float = 0.72,
        low_conf_dup_iou_thresh: float = 0.55,
    ):
        self.smooth_alpha = smooth_alpha
        self.holdover_frames = holdover_frames
        self.min_confirm_age = min_confirm_age
        self.class_vote_window = class_vote_window
        self.min_coast_conf = min_coast_conf
        self.edge_exit_margin = edge_exit_margin
        self.adaptive_smoothing = adaptive_smoothing
        self.alpha_min = alpha_min
        self.alpha_max = alpha_max
        self.class_hysteresis_margin = class_hysteresis_margin
        self.class_switch_streak = class_switch_streak
        self.duplicate_iou_thresh = duplicate_iou_thresh
        self.low_conf_dup_iou_thresh = low_conf_dup_iou_thresh

        self._ema_boxes: Dict[int, np.ndarray] = {}
        self._ema_confs: Dict[int, float] = {}
        self._vel_ema: Dict[int, np.ndarray] = {}
        self._class_scores: Dict[int, Dict[Tuple[int, str], float]] = {}
        self._active_class: Dict[int, Tuple[int, str]] = {}
        self._pending_class: Dict[int, Tuple[Tuple[int, str], int]] = {}
        self._last_objects: Dict[int, TrackedObject] = {}
        self._missed_counts: Dict[int, int] = {}
        self._pending_coast_boxes: Dict[int, int] = {}

        # Anti-flicker, duplicate suppression & stale-ghost metrics
        self.coasted_emissions: int = 0
        self.coasted_recovered_boxes: int = 0
        self.coasted_stale_ghost_boxes: int = 0
        self.dropouts_recovered: int = 0
        self.edge_exit_suppressed: int = 0
        self.duplicate_coasted_suppressed: int = 0
        self.duplicate_observed_suppressed: int = 0
        self.class_switches_suppressed: int = 0

    def reset(self) -> None:
        self._ema_boxes.clear()
        self._ema_confs.clear()
        self._vel_ema.clear()
        self._class_scores.clear()
        self._active_class.clear()
        self._pending_class.clear()
        self._last_objects.clear()
        self._missed_counts.clear()
        self._pending_coast_boxes.clear()
        self.coasted_emissions = 0
        self.coasted_recovered_boxes = 0
        self.coasted_stale_ghost_boxes = 0
        self.dropouts_recovered = 0
        self.edge_exit_suppressed = 0
        self.duplicate_coasted_suppressed = 0
        self.duplicate_observed_suppressed = 0
        self.class_switches_suppressed = 0

    def _is_exiting_frame(self, box: Tuple[int, int, int, int], frame_shape: Optional[Tuple[int, int]]) -> bool:
        if frame_shape is None:
            return False
        fh, fw = frame_shape
        if fh <= 0 or fw <= 0:
            return False
        x1, y1, x2, y2 = box
        mx = fw * self.edge_exit_margin
        my = fh * self.edge_exit_margin
        return x1 <= mx or y1 <= my or x2 >= (fw - mx) or y2 >= (fh - my)

    def _compute_adaptive_alpha(
        self,
        tid: int,
        raw_box: np.ndarray,
        conf: float,
        was_coasting: bool,
    ) -> float:
        if not self.adaptive_smoothing or tid not in self._ema_boxes:
            return self.smooth_alpha
        prev_box = self._ema_boxes[tid]
        prev_cx = 0.5 * (prev_box[0] + prev_box[2])
        prev_cy = 0.5 * (prev_box[1] + prev_box[3])
        raw_cx = 0.5 * (raw_box[0] + raw_box[2])
        raw_cy = 0.5 * (raw_box[1] + raw_box[3])
        disp = float(np.hypot(raw_cx - prev_cx, raw_cy - prev_cy))
        diag = float(np.hypot(max(1.0, raw_box[2] - raw_box[0]), max(1.0, raw_box[3] - raw_box[1])))
        disp_ratio = disp / max(1.0, diag)

        # Ramp from alpha_min (slow/stationary) to alpha_max (fast-moving vehicles)
        t = min(1.0, max(0.0, (disp_ratio - 0.02) / 0.10))
        alpha = self.alpha_min + t * (self.alpha_max - self.alpha_min)

        if conf < 0.35:
            alpha *= 0.85
        if was_coasting:
            alpha = max(alpha, 0.85)
        return float(min(0.96, max(0.15, alpha)))

    def _update_class_with_hysteresis(self, tid: int, cls_id: int, cls_name: str, conf: float) -> Tuple[int, str]:
        obs_pair = (cls_id, cls_name)
        scores = self._class_scores.setdefault(tid, {})
        for k in list(scores.keys()):
            scores[k] *= 0.75
        scores[obs_pair] = scores.get(obs_pair, 0.0) + max(0.1, conf)

        if tid not in self._active_class:
            self._active_class[tid] = obs_pair
            self._pending_class.pop(tid, None)
            return obs_pair

        cur_pair = self._active_class[tid]
        if obs_pair == cur_pair:
            self._pending_class.pop(tid, None)
            return cur_pair

        cand_pair, streak = self._pending_class.get(tid, (obs_pair, 0))
        streak = (streak + 1) if cand_pair == obs_pair else 1
        self._pending_class[tid] = (obs_pair, streak)

        cur_score = scores.get(cur_pair, 0.0)
        obs_score = scores.get(obs_pair, 0.0)
        if streak >= self.class_switch_streak and obs_score >= (cur_score * self.class_hysteresis_margin):
            self._active_class[tid] = obs_pair
            self._pending_class.pop(tid, None)
            return obs_pair

        self.class_switches_suppressed += 1
        return cur_pair

    def _reconcile_duplicates(
        self,
        observed: List[TrackedObject],
        coasted: List[TrackedObject],
    ) -> List[TrackedObject]:
        # 1. Suppress coasted tracks overlapping an active real detection (ID re-assignment overlap)
        kept_coasted: List[TrackedObject] = []
        for c_obj in coasted:
            suppressed = False
            for d_obj in observed:
                if not _same_supercategory(c_obj.class_name, d_obj.class_name):
                    continue
                iou = _bbox_iou(c_obj.bbox, d_obj.bbox)
                thresh = 0.45 if c_obj.class_name == d_obj.class_name else 0.65
                if iou >= thresh:
                    suppressed = True
                    self.duplicate_coasted_suppressed += 1
                    # Undo coasted credit & retire stale coasted state cleanly
                    self._pending_coast_boxes.pop(c_obj.track_id, None)
                    self._ema_boxes.pop(c_obj.track_id, None)
                    self._ema_confs.pop(c_obj.track_id, None)
                    self._vel_ema.pop(c_obj.track_id, None)
                    self._class_scores.pop(c_obj.track_id, None)
                    self._active_class.pop(c_obj.track_id, None)
                    self._pending_class.pop(c_obj.track_id, None)
                    self._last_objects.pop(c_obj.track_id, None)
                    self._missed_counts.pop(c_obj.track_id, None)
                    break
            if not suppressed:
                kept_coasted.append(c_obj)

        # 2. Conservative reconciliation among active observed tracks (true double-box on same physical object)
        # Sort priority: established tracks first, then higher confidence
        ordered = sorted(observed, key=lambda o: (o.track_age >= 2, o.track_age, o.confidence), reverse=True)
        kept_observed: List[TrackedObject] = []
        for obj in ordered:
            is_dup = False
            area_obj = max(1, (obj.bbox[2] - obj.bbox[0]) * (obj.bbox[3] - obj.bbox[1]))
            for keeper in kept_observed:
                if not _same_supercategory(obj.class_name, keeper.class_name):
                    continue
                iou = _bbox_iou(obj.bbox, keeper.bbox)
                # Suppress loose low-conf recovered boxes overlapping an established higher-conf track
                if obj.is_low_conf_recovered and iou >= self.low_conf_dup_iou_thresh:
                    is_dup = True
                    self.duplicate_observed_suppressed += 1
                    break
                if iou >= self.duplicate_iou_thresh:
                    area_k = max(1, (keeper.bbox[2] - keeper.bbox[0]) * (keeper.bbox[3] - keeper.bbox[1]))
                    area_ratio = min(area_obj, area_k) / max(area_obj, area_k)
                    if area_ratio >= 0.60:
                        is_dup = True
                        self.duplicate_observed_suppressed += 1
                        break
            if not is_dup:
                kept_observed.append(obj)

        return kept_observed + kept_coasted

    def update(
        self,
        raw_tracks: List[TrackedObject],
        frame_index: int,
        timestamp: float,
        frame_shape: Optional[Tuple[int, int]] = None,
    ) -> List[TrackedObject]:
        """Smooths observed tracks and coasts recently missed confirmed tracks."""
        seen_ids = set()
        observed_out: List[TrackedObject] = []

        for obj in raw_tracks:
            tid = obj.track_id
            seen_ids.add(tid)

            was_coasting = self._missed_counts.get(tid, 0) > 0
            if was_coasting:
                self.dropouts_recovered += 1
                self.coasted_recovered_boxes += self._pending_coast_boxes.get(tid, 0)
            self._missed_counts[tid] = 0
            self._pending_coast_boxes[tid] = 0

            raw_box = np.array(obj.bbox, dtype=np.float32)
            if self.smooth_alpha > 0.0 and tid in self._ema_boxes:
                prev_box = self._ema_boxes[tid]
                eff_alpha = self._compute_adaptive_alpha(tid, raw_box, obj.confidence, was_coasting)
                smoothed_box = (eff_alpha * raw_box) + ((1.0 - eff_alpha) * prev_box)
                smoothed_conf = (eff_alpha * obj.confidence) + ((1.0 - eff_alpha) * self._ema_confs[tid])

                raw_delta = np.array([
                    0.5 * ((raw_box[0] + raw_box[2]) - (prev_box[0] + prev_box[2])),
                    0.5 * ((raw_box[1] + raw_box[3]) - (prev_box[1] + prev_box[3])),
                ], dtype=np.float32)
                if tid in self._vel_ema:
                    self._vel_ema[tid] = (0.5 * raw_delta) + (0.5 * self._vel_ema[tid])
                else:
                    self._vel_ema[tid] = raw_delta
            else:
                smoothed_box = raw_box
                smoothed_conf = obj.confidence
                self._vel_ema[tid] = np.zeros(2, dtype=np.float32)

            self._ema_boxes[tid] = smoothed_box
            self._ema_confs[tid] = smoothed_conf

            stable_cls_id, stable_cls_name = self._update_class_with_hysteresis(
                tid, obj.class_id, obj.class_name, obj.confidence
            )

            sx1, sy1, sx2, sy2 = [int(round(v)) for v in smoothed_box]
            scx = float((sx1 + sx2) / 2.0)
            scy = float((sy1 + sy2) / 2.0)

            smoothed_obj = TrackedObject(
                track_id=tid,
                class_id=stable_cls_id,
                class_name=stable_cls_name,
                confidence=float(smoothed_conf),
                bbox=(sx1, sy1, sx2, sy2),
                center_x=scx,
                center_y=scy,
                frame_index=frame_index,
                timestamp=timestamp,
                track_age=obj.track_age,
                last_seen=frame_index,
                history=obj.history,
                is_coasted=False,
                is_low_conf_recovered=obj.is_low_conf_recovered,
            )
            self._last_objects[tid] = smoothed_obj
            observed_out.append(smoothed_obj)

        # Coast missing confirmed tracks within holdover_frames
        coasted_out: List[TrackedObject] = []
        if self.holdover_frames > 0:
            expired = []
            for tid, prev_obj in list(self._last_objects.items()):
                if tid in seen_ids:
                    continue
                missed = self._missed_counts.get(tid, 0) + 1
                next_conf = float(prev_obj.confidence * 0.88)

                if prev_obj.track_age < self.min_confirm_age or missed > self.holdover_frames or next_conf < self.min_coast_conf:
                    expired.append(tid)
                    continue

                if self._is_exiting_frame(prev_obj.bbox, frame_shape):
                    self.edge_exit_suppressed += 1
                    expired.append(tid)
                    continue

                self._missed_counts[tid] = missed
                self._pending_coast_boxes[tid] = self._pending_coast_boxes.get(tid, 0) + 1
                self.coasted_emissions += 1

                vel = self._vel_ema.get(tid, np.zeros(2, dtype=np.float32))
                dx, dy = float(0.85 * vel[0]), float(0.85 * vel[1])
                shifted_box = self._ema_boxes[tid] + np.array([dx, dy, dx, dy], dtype=np.float32)
                self._ema_boxes[tid] = shifted_box
                cx1, cy1, cx2, cy2 = [int(round(v)) for v in shifted_box]

                coasted_obj = TrackedObject(
                    track_id=tid,
                    class_id=prev_obj.class_id,
                    class_name=prev_obj.class_name,
                    confidence=next_conf,
                    bbox=(cx1, cy1, cx2, cy2),
                    center_x=float((cx1 + cx2) / 2.0),
                    center_y=float((cy1 + cy2) / 2.0),
                    frame_index=frame_index,
                    timestamp=timestamp,
                    track_age=prev_obj.track_age,
                    last_seen=prev_obj.last_seen,
                    history=prev_obj.history,
                    is_coasted=True,
                    is_low_conf_recovered=False,
                )
                self._last_objects[tid] = coasted_obj
                coasted_out.append(coasted_obj)

            for tid in expired:
                self.coasted_stale_ghost_boxes += self._pending_coast_boxes.pop(tid, 0)
                self._ema_boxes.pop(tid, None)
                self._ema_confs.pop(tid, None)
                self._vel_ema.pop(tid, None)
                self._class_scores.pop(tid, None)
                self._active_class.pop(tid, None)
                self._pending_class.pop(tid, None)
                self._last_objects.pop(tid, None)
                self._missed_counts.pop(tid, None)

        return self._reconcile_duplicates(observed_out, coasted_out)


class ObjectTracker:
    """
    Modular Multi-Object Tracker integrating YOLO26 object detection with ByteTrack.
    """

    def __init__(
        self,
        detector: Optional[ObjectDetector] = None,
        tracker_type: str = "bytetrack.yaml",
        max_history: int = 30,
        max_lost_frames: int = 30,
        smooth_alpha: float = 0.0,
        holdover_frames: int = 0,
        low_conf_recovery: bool = False,
        track_conf: float = 0.10,
        recovered_conf_floor: float = 0.20,
    ):
        """
        Initializes the ObjectTracker.

        Args:
            detector (Optional[ObjectDetector]): ObjectDetector instance to use.
            tracker_type (str): Tracker configuration file (default: 'bytetrack.yaml').
            max_history (int): Maximum past trajectory points to retain per track.
            max_lost_frames (int): Frames after which lost tracks are retired from memory.
            smooth_alpha (float): EMA smoothing factor (0.0 disables smoothing for legacy mode).
            holdover_frames (int): Missing-frame grace buffer for confirmed tracks (0 disables).
            low_conf_recovery (bool): Feed low-conf detections (down to track_conf) to ByteTrack
                so second-stage association can recover occluded/foggy tracks while gating new
                unconfirmed tracks at detector.conf_threshold.
            track_conf (float): Confidence floor passed to model.track when low_conf_recovery=True.
        """
        self.detector = detector or ObjectDetector()
        self.tracker_type = tracker_type
        self.max_history = max_history
        self.max_lost_frames = max_lost_frames
        self.low_conf_recovery = low_conf_recovery
        self.track_conf = track_conf
        self.recovered_conf_floor = recovered_conf_floor
        self.smoother: Optional[TemporalTrackSmoother] = (
            TemporalTrackSmoother(smooth_alpha=smooth_alpha, holdover_frames=holdover_frames)
            if (smooth_alpha > 0.0 or holdover_frames > 0)
            else None
        )

        # Internal persistent state tracking
        self.track_histories: Dict[int, Deque[Tuple[float, float]]] = {}
        self.track_ages: Dict[int, int] = {}
        self.track_last_seen: Dict[int, int] = {}
        self.active_tracks: Dict[int, TrackedObject] = {}
        self.total_unique_tracks: int = 0
        self._seen_track_ids = set()
        self._verified_high_conf_ids = set()
        self.low_conf_recovered_obs: int = 0
        self.low_conf_unverified_filtered: int = 0
        self.last_infer_track_ms: float = 0.0
        self.last_smooth_ms: float = 0.0

        logger.info(
            f"ObjectTracker initialized with '{self.tracker_type}' on device '{self.detector.device}' "
            f"(imgsz default: {self.detector.default_imgsz})."
        )

    def reset(self) -> None:
        """Resets the internal tracking state when switching streams or videos."""
        self.track_histories.clear()
        self.track_ages.clear()
        self.track_last_seen.clear()
        self.active_tracks.clear()
        self.total_unique_tracks = 0
        self._seen_track_ids.clear()
        self._verified_high_conf_ids.clear()
        self.low_conf_recovered_obs = 0
        self.low_conf_unverified_filtered = 0
        if self.smoother is not None:
            self.smoother.reset()

        # Reset predictor tracker state if initialized in Ultralytics
        if hasattr(self.detector.model, "predictor") and self.detector.model.predictor is not None:
            if hasattr(self.detector.model.predictor, "trackers"):
                for trk in self.detector.model.predictor.trackers:
                    if hasattr(trk, "reset"):
                        trk.reset()
        logger.info("ObjectTracker state reset successfully.")

    def warmup(self, imgsz: Optional[int] = None, num_frames: int = 3) -> None:
        """Executes warm-up frames for both detection and tracking models."""
        target_sz = imgsz if imgsz is not None else self.detector.default_imgsz
        if "cuda" not in str(self.detector.device).lower() or not torch.cuda.is_available():
            return

        logger.info(f"Executing Tracker CUDA warm-up ({num_frames} frames at imgsz={target_sz})...")
        dummy_frame = np.zeros((target_sz, target_sz, 3), dtype=np.uint8)

        for _ in range(num_frames):
            torch.cuda.synchronize()
            _ = self.detector.model.track(
                source=dummy_frame,
                persist=True,
                tracker=self.tracker_type,
                device=self.detector.device,
                imgsz=target_sz,
                conf=self.detector.conf_threshold,
                classes=list(self.detector.target_classes.keys()),
                verbose=False,
            )
            torch.cuda.synchronize()
        self.reset()
        logger.info("Tracker CUDA warm-up complete. Steady-state tracking ready.")

    def track(
        self,
        frame: np.ndarray,
        frame_index: int = 0,
        timestamp: float = 0.0,
        imgsz: Optional[int] = None,
    ) -> List[TrackedObject]:
        """
        Runs detection and persistent tracking on a single video frame.

        Args:
            frame (np.ndarray): Input frame (BGR format).
            frame_index (int): Current frame sequence index.
            timestamp (float): Current playback timestamp in seconds.
            imgsz (Optional[int]): Inference size (default: 1280 on CUDA, 640 on CPU).

        Returns:
            List[TrackedObject]: List of currently active tracked objects with persistent IDs.
        """
        if frame is None or frame.size == 0:
            logger.warning("Empty frame passed to track(). Returning empty list.")
            return []

        effective_imgsz = imgsz if imgsz is not None else self.detector.default_imgsz
        infer_conf = self.track_conf if self.low_conf_recovery else self.detector.conf_threshold
        t_infer0 = time.perf_counter()

        # Execute Ultralytics tracking with state persistence
        results = self.detector.model.track(
            source=frame,
            persist=True,
            tracker=self.tracker_type,
            device=self.detector.device,
            imgsz=effective_imgsz,
            conf=infer_conf,
            classes=list(self.detector.target_classes.keys()),
            verbose=False,
        )

        current_frame_tracks: List[TrackedObject] = []
        current_active_ids = set()

        boxes = results[0].boxes if (results and len(results) > 0) else None
        if boxes is not None and len(boxes) > 0:
            for box in boxes:
                # If tracker has not assigned an ID yet (unconfirmed track), skip
                if box.id is None:
                    continue

                track_id = int(box.id[0].item())
                cls_id = int(box.cls[0].item())
                conf = float(box.conf[0].item())
                is_low_conf_rec = False

                if self.low_conf_recovery:
                    if conf >= self.detector.conf_threshold:
                        self._verified_high_conf_ids.add(track_id)
                    elif track_id in self._verified_high_conf_ids and conf >= self.recovered_conf_floor:
                        self.low_conf_recovered_obs += 1
                        is_low_conf_rec = True
                    else:
                        self.low_conf_unverified_filtered += 1
                        continue

                xyxy = box.xyxy[0].cpu().numpy().astype(int)

                class_name = self.detector.target_classes.get(cls_id, f"class_{cls_id}")
                x1, y1, x2, y2 = int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3])
                cx = float((x1 + x2) / 2.0)
                cy = float((y1 + y2) / 2.0)

                # Update unique track counters
                if track_id not in self._seen_track_ids:
                    self._seen_track_ids.add(track_id)
                    self.total_unique_tracks += 1

                # Update track age
                self.track_ages[track_id] = self.track_ages.get(track_id, 0) + 1
                self.track_last_seen[track_id] = frame_index

                # Update center point trajectory history
                if track_id not in self.track_histories:
                    self.track_histories[track_id] = deque(maxlen=self.max_history)
                self.track_histories[track_id].append((cx, cy))

                tracked_obj = TrackedObject(
                    track_id=track_id,
                    class_id=cls_id,
                    class_name=class_name,
                    confidence=conf,
                    bbox=(x1, y1, x2, y2),
                    center_x=cx,
                    center_y=cy,
                    frame_index=frame_index,
                    timestamp=timestamp,
                    track_age=self.track_ages[track_id],
                    last_seen=frame_index,
                    history=list(self.track_histories[track_id]),
                    is_low_conf_recovered=is_low_conf_rec,
                )

                current_frame_tracks.append(tracked_obj)
                current_active_ids.add(track_id)
                self.active_tracks[track_id] = tracked_obj

        # Prune stale tracks that have left the frame beyond max_lost_frames
        stale_ids = [
            tid for tid, last_f in self.track_last_seen.items()
            if (frame_index - last_f) > self.max_lost_frames
        ]
        for tid in stale_ids:
            self.track_histories.pop(tid, None)
            self.track_ages.pop(tid, None)
            self.track_last_seen.pop(tid, None)
            self.active_tracks.pop(tid, None)
            self._verified_high_conf_ids.discard(tid)

        self.last_infer_track_ms = (time.perf_counter() - t_infer0) * 1000.0
        if self.smoother is not None:
            t_sm0 = time.perf_counter()
            smoothed = self.smoother.update(
                current_frame_tracks,
                frame_index,
                timestamp,
                frame_shape=(frame.shape[0], frame.shape[1]),
            )
            self.last_smooth_ms = (time.perf_counter() - t_sm0) * 1000.0
            return smoothed

        self.last_smooth_ms = 0.0
        return current_frame_tracks

    def get_track_statistics(self) -> Dict[str, Any]:
        """Returns diagnostic statistics about tracking lifetime and current active objects."""
        active_counts: Dict[str, int] = {}
        for track in self.active_tracks.values():
            active_counts[track.class_name] = active_counts.get(track.class_name, 0) + 1

        stats: Dict[str, Any] = {
            "total_unique_tracks": self.total_unique_tracks,
            "current_active_tracks": len(self.active_tracks),
            "active_counts_by_class": active_counts,
            "low_conf_recovered_obs": self.low_conf_recovered_obs,
            "low_conf_unverified_filtered": self.low_conf_unverified_filtered,
        }
        if self.smoother is not None:
            stats["coasted_emissions"] = self.smoother.coasted_emissions
            stats["coasted_recovered_boxes"] = self.smoother.coasted_recovered_boxes
            stats["coasted_stale_ghost_boxes"] = self.smoother.coasted_stale_ghost_boxes
            stats["dropouts_recovered"] = self.smoother.dropouts_recovered
            stats["edge_exit_suppressed"] = self.smoother.edge_exit_suppressed
            stats["duplicate_coasted_suppressed"] = self.smoother.duplicate_coasted_suppressed
            stats["duplicate_observed_suppressed"] = self.smoother.duplicate_observed_suppressed
            stats["class_switches_suppressed"] = self.smoother.class_switches_suppressed
        return stats
