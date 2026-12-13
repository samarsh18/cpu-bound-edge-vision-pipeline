"""
Rider-Centric Intelligent HMI - AI Object & Vehicle Detection Module (Milestone 2)

This module implements real-time AI object detection for two-wheeler rider assistance,
focusing on key road users: cars, motorcycles, bicycles, buses, trucks, and pedestrians.

Baseline Model: YOLO26n (yolo26n.pt) via Ultralytics
License Notice: Ultralytics open-source software and YOLO models are published under AGPL-3.0.
                Review licensing terms before commercial distribution.
"""

import argparse
import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from ultralytics import YOLO

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger("ObjectDetector")

# Project root path resolution
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_VIDEO_PATH = PROJECT_ROOT / "video" / "14340573_2160_3840_30fps.mp4"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "output"

# Target COCO road class mappings
TARGET_CLASSES: Dict[int, str] = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

# High-visibility color palette for object classes (BGR format)
CLASS_COLORS: Dict[str, Tuple[int, int, int]] = {
    "person": (0, 0, 255),       # Red
    "bicycle": (255, 255, 0),    # Cyan
    "car": (0, 255, 0),          # Green
    "motorcycle": (0, 165, 255), # Bright Orange
    "bus": (0, 215, 255),        # Gold Yellow
    "truck": (255, 0, 255),      # Magenta
}


@dataclass
class Detection:
    """Represents a single object detection result."""
    class_id: int
    class_name: str
    confidence: float
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2) in native 4K frame pixels


class ObjectDetector:
    """
    Modular object detector wrapping YOLO26 model for traffic object detection.
    """

    def __init__(
        self,
        model_name: str = "yolo26n.pt",
        device: Optional[str] = None,
        conf_threshold: float = 0.35,
        target_classes: Optional[Dict[int, str]] = None,
    ):
        self.model_name = model_name
        self.conf_threshold = conf_threshold
        self.target_classes = target_classes or TARGET_CLASSES

        # Determine execution device (CUDA vs CPU)
        if device is None:
            if torch.cuda.is_available():
                self.device = "cuda:0"
                gpu_name = torch.cuda.get_device_name(0)
                cuda_ver = torch.version.cuda
                logger.info(f"GPU Acceleration Enabled: {gpu_name} (PyTorch CUDA {cuda_ver})")
            else:
                self.device = "cpu"
                logger.info("PyTorch CUDA not available; using CPU for inference.")
        else:
            self.device = device
            logger.info(f"Target execution device explicitly set to: {self.device}")

        # Ensure models directory exists for local weights storage
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        model_path = MODELS_DIR / self.model_name

        # Fallback to model name if not cached locally
        model_source = str(model_path) if model_path.exists() else self.model_name

        logger.info(f"Loading YOLO model: {self.model_name} onto {self.device}...")
        try:
            self.model = YOLO(model_source)
            logger.info(f"YOLO model '{self.model_name}' loaded successfully.")
        except Exception as e:
            logger.error(f"Failed to load YOLO model '{self.model_name}': {e}")
            raise e

    @property
    def default_imgsz(self) -> int:
        """
        Dynamically selects runtime default inference size:
        - 1280 when running with CUDA acceleration.
        - 640 when running on CPU fallback.
        """
        return 1280 if "cuda" in str(self.device).lower() else 640

    def warmup(self, imgsz: Optional[int] = None, num_frames: int = 3) -> None:
        """
        Executes a short CUDA warm-up with dummy frames to initialize
        CUDA context, cuDNN kernels, and memory allocator.
        Prevents cold-start latency spikes from affecting production frames.
        """
        if "cuda" not in str(self.device).lower() or not torch.cuda.is_available():
            return

        target_sz = imgsz if imgsz is not None else self.default_imgsz
        logger.info(f"Executing CUDA warm-up ({num_frames} frames at imgsz={target_sz}) on {self.device}...")
        dummy_frame = np.zeros((target_sz, target_sz, 3), dtype=np.uint8)

        for _ in range(num_frames):
            torch.cuda.synchronize()
            _ = self.model.predict(
                source=dummy_frame,
                device=self.device,
                imgsz=target_sz,
                conf=self.conf_threshold,
                classes=list(self.target_classes.keys()),
                verbose=False,
            )
            torch.cuda.synchronize()

        logger.info("CUDA warm-up complete. Steady-state inference ready.")

    def detect(self, frame: np.ndarray, imgsz: Optional[int] = None) -> List[Detection]:
        """
        Runs object detection on a single frame at native resolution.

        Args:
            frame (np.ndarray): Input image/frame (BGR format).
            imgsz (Optional[int]): Inference image size resolution (default: 1280 on CUDA, 640 on CPU).

        Returns:
            List[Detection]: List of detected objects with native-pixel bounding boxes.
        """
        if frame is None or frame.size == 0:
            logger.warning("Empty frame passed to detect(). Returning empty detections.")
            return []

        effective_imgsz = imgsz if imgsz is not None else self.default_imgsz

        # Run inference filtering by target COCO class IDs
        results = self.model.predict(
            source=frame,
            device=self.device,
            imgsz=effective_imgsz,
            conf=self.conf_threshold,
            classes=list(self.target_classes.keys()),
            verbose=False,
        )

        detections: List[Detection] = []

        if not results or len(results) == 0:
            return detections

        result = results[0]
        boxes = result.boxes

        if boxes is None or len(boxes) == 0:
            return detections

        for box in boxes:
            cls_id = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            xyxy = box.xyxy[0].cpu().numpy().astype(int)

            class_name = self.target_classes.get(cls_id, f"class_{cls_id}")
            x1, y1, x2, y2 = int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3])

            detections.append(
                Detection(
                    class_id=cls_id,
                    class_name=class_name,
                    confidence=conf,
                    bbox=(x1, y1, x2, y2),
                )
            )

        return detections


class HUDVisualizer:
    """
    Modular HUD visualizer responsible for rendering crisp, dynamically scaled,
    high-contrast telemetry and bounding box overlays on the display window.
    Supports detection, multi-object tracking, and Milestone 4 scene understanding.
    """

    @staticmethod
    def clip_polyline_to_road_roi(
        points: np.ndarray,
        y_min_px: int,
        y_max_px: int,
        x_min_px: int = 0,
        x_max_px: int = 999999,
    ) -> Optional[np.ndarray]:
        """
        Geometrically clips a polyline against the valid road visualization ROI.

        Ensures no line segment extends above y_min_px (into the sky/horizon).
        Computes the exact linear intersection at y_min_px when a segment crosses
        the horizon boundary, terminating cleanly at the road boundary.

        Args:
            points (np.ndarray): Array of integer (x, y) coordinates shape (N, 2).
            y_min_px (int): Top horizon cutoff in display pixels (e.g. 0.58 * disp_h).
            y_max_px (int): Bottom cutoff in display pixels (e.g. 0.98 * disp_h).
            x_min_px (int): Left display boundary.
            x_max_px (int): Right display boundary.

        Returns:
            Optional[np.ndarray]: Clipped polyline points shape (M, 2), or None if completely outside.
        """
        if points is None or len(points) < 2:
            return None

        clipped_pts = []
        for i in range(len(points) - 1):
            p1 = points[i]
            p2 = points[i + 1]

            x1, y1 = float(p1[0]), float(p1[1])
            x2, y2 = float(p2[0]), float(p2[1])

            # Both points above top cutoff (in sky): reject segment
            if y1 < y_min_px and y2 < y_min_px:
                continue

            # Both points below bottom cutoff: reject segment
            if y1 > y_max_px and y2 > y_max_px:
                continue

            # P1 in sky, P2 on road -> calculate exact geometric intersection with y_min_px
            if y1 < y_min_px and y2 >= y_min_px:
                if abs(y2 - y1) > 1e-4:
                    t = (y_min_px - y1) / (y2 - y1)
                    x_intersect = x1 + t * (x2 - x1)
                    clipped_pts.append([int(np.clip(x_intersect, x_min_px, x_max_px)), y_min_px])
                clipped_pts.append([int(np.clip(x2, x_min_px, x_max_px)), int(np.clip(y2, y_min_px, y_max_px))])

            # P1 on road, P2 in sky -> calculate exact geometric intersection with y_min_px
            elif y1 >= y_min_px and y2 < y_min_px:
                if not clipped_pts:
                    clipped_pts.append([int(np.clip(x1, x_min_px, x_max_px)), int(np.clip(y1, y_min_px, y_max_px))])
                if abs(y2 - y1) > 1e-4:
                    t = (y_min_px - y1) / (y2 - y1)
                    x_intersect = x1 + t * (x2 - x1)
                    clipped_pts.append([int(np.clip(x_intersect, x_min_px, x_max_px)), y_min_px])

            # Both points on road within [y_min_px, y_max_px]
            else:
                if not clipped_pts:
                    clipped_pts.append([int(np.clip(x1, x_min_px, x_max_px)), int(np.clip(y1, y_min_px, y_max_px))])
                clipped_pts.append([int(np.clip(x2, x_min_px, x_max_px)), int(np.clip(y2, y_min_px, y_max_px))])

        if len(clipped_pts) < 2:
            return None

        return np.array(clipped_pts, dtype=np.int32)

    @staticmethod
    def render(
        display_frame: np.ndarray,
        detections: List[Any],
        native_shape: Tuple[int, int],
        fps: float,
        inference_ms: float,
        model_name: str,
        device: str,
        tracker_name: Optional[str] = None,
        active_tracks: Optional[int] = None,
        scene_summary: Optional[Any] = None,
        rider_entities: Optional[List[Any]] = None,
        rider_summary: Optional[Any] = None,
        lane_summary: Optional[Any] = None,
        road_lanes: Optional[List[Any]] = None,
        lane_boundaries: Optional[List[Any]] = None,
        object_lane_map: Optional[Dict[int, str]] = None,
        render_lane_y_min: float = 0.58,
        render_lane_y_max: float = 0.98,
    ) -> np.ndarray:
        """
        Draws bounding boxes, confidence labels, lane overlays, and telemetry HUD directly onto the display frame.

        Args:
            display_frame (np.ndarray): Resized display frame (e.g. 450x800).
            detections (List[Any]): Native 4K detections, TrackedObject, or SceneObject instances.
            native_shape (Tuple[int, int]): Native frame dimensions (height, width).
            fps (float): Execution frames per second.
            inference_ms (float): Inference latency per frame in ms.
            model_name (str): YOLO model identifier.
            device (str): Execution device (CPU/CUDA).
            tracker_name (Optional[str]): Active tracker name (e.g. 'ByteTrack') or None.
            active_tracks (Optional[int]): Number of active tracked entities.
            scene_summary (Optional[Any]): Milestone 4 SceneSummary instance or None.
            rider_entities (Optional[List[Any]]): Milestone 5 RiderEntity instances or None.
            rider_summary (Optional[Any]): Milestone 5 RiderAssociationSummary instance or None.
            lane_summary (Optional[Any]): Milestone 6 LaneSummary instance or None.
            road_lanes (Optional[List[Any]]): Milestone 6 RoadLane instances or None.
            lane_boundaries (Optional[List[Any]]): Milestone 6 LaneBoundary instances or None.
            object_lane_map (Optional[Dict[int, str]]): Mapping of track_id to assigned lane.
            render_lane_y_min (float): Top horizon cutoff for lane boundary rendering (default: 0.58).
            render_lane_y_max (float): Bottom cutoff for lane boundary rendering (default: 0.98).

        Returns:
            np.ndarray: Display frame with scaled, crisp HUD overlay.
        """
        canvas = display_frame.copy()
        disp_h, disp_w = canvas.shape[:2]
        native_h, native_w = native_shape

        scale_x = disp_w / native_w if native_w > 0 else 1.0
        scale_y = disp_h / native_h if native_h > 0 else 1.0

        # Dynamic scaling factors for text and boxes proportional to display width
        box_thickness = max(2, int(disp_w / 225))
        font_scale = max(0.44, disp_w / 950.0)
        sub_font_scale = max(0.36, disp_w / 1150.0)
        font_thick = 2 if disp_w >= 600 else 1
        sub_font_thick = 1

        counts: Dict[str, int] = {}

        # Build quick lookups for rider entities
        person_to_rider: Dict[int, Any] = {}
        motorcycle_to_rider: Dict[int, Any] = {}
        if rider_entities:
            for re in rider_entities:
                person_to_rider[re.person_track_id] = re
                motorcycle_to_rider[re.motorcycle_track_id] = re

        # 1. Render Scaled Bounding Boxes & Object Labels
        for det in detections:
            x1_n, y1_n, x2_n, y2_n = det.bbox
            x1 = max(0, min(disp_w - 1, int(x1_n * scale_x)))
            y1 = max(0, min(disp_h - 1, int(y1_n * scale_y)))
            x2 = max(0, min(disp_w - 1, int(x2_n * scale_x)))
            y2 = max(0, min(disp_h - 1, int(y2_n * scale_y)))

            counts[det.class_name] = counts.get(det.class_name, 0) + 1
            color = CLASS_COLORS.get(det.class_name, (0, 255, 0))

            # Bounding Box
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, box_thickness)

            # High-Contrast Label Banner (Track ID, Scene Semantics & Rider Association)
            has_scene = hasattr(det, "horizontal_zone")
            has_track = hasattr(det, "track_id")

            if has_track and det.class_name == "motorcycle" and det.track_id in motorcycle_to_rider:
                re = motorcycle_to_rider[det.track_id]
                top_label = f"MOTORCYCLE #{det.track_id} | RIDER #{re.rider_entity_id}"
                sub_label = f"RIDER #{re.rider_entity_id} ({re.association_state}) | {det.horizontal_zone} | {det.distance_category}"
            elif has_track and det.class_name == "person" and det.track_id in person_to_rider:
                re = person_to_rider[det.track_id]
                top_label = f"PERSON #{det.track_id} | RIDER #{re.rider_entity_id}"
                sub_label = f"ON M#{re.motorcycle_track_id} ({re.association_state}) | {det.horizontal_zone}"
            elif has_track:
                state_tag = " [PRED]" if getattr(det, "is_coasted", False) else (" [REC]" if getattr(det, "is_low_conf_recovered", False) else "")
                top_label = f"{det.class_name.upper()} #{det.track_id} {int(det.confidence * 100)}%{state_tag}"
                sub_label = f"{det.horizontal_zone} | {det.distance_category} | {det.motion_state}" if has_scene else None
            else:
                top_label = f"{det.class_name.upper()} {int(det.confidence * 100)}%"
                sub_label = f"{det.horizontal_zone} | {det.distance_category} | {det.motion_state}" if has_scene else None

            (tw, th), _ = cv2.getTextSize(top_label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thick)

            if sub_label:
                (stw, sth), _ = cv2.getTextSize(sub_label, cv2.FONT_HERSHEY_SIMPLEX, sub_font_scale, sub_font_thick)
                banner_w = max(tw, stw) + 10
                banner_h = th + sth + 12
                banner_y1 = max(0, y1 - banner_h)
                banner_y2 = y1
                banner_x2 = min(disp_w, x1 + banner_w)

                mid_y = banner_y1 + th + 6
                # Top half: class color background
                cv2.rectangle(canvas, (x1, banner_y1), (banner_x2, mid_y), color, -1)
                # Bottom half: dark background
                cv2.rectangle(canvas, (x1, mid_y), (banner_x2, banner_y2), (20, 20, 20), -1)
                cv2.rectangle(canvas, (x1, banner_y1), (banner_x2, banner_y2), color, 1)

                top_text_color = (0, 0, 0) if color in ((255, 255, 0), (0, 215, 255)) else (255, 255, 255)
                cv2.putText(
                    canvas,
                    top_label,
                    (x1 + 4, banner_y1 + th + 3),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale,
                    top_text_color,
                    font_thick,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    canvas,
                    sub_label,
                    (x1 + 4, banner_y2 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    sub_font_scale,
                    (0, 255, 255),
                    sub_font_thick,
                    cv2.LINE_AA,
                )
            else:
                banner_y1 = max(0, y1 - th - 8)
                banner_y2 = y1
                banner_x2 = min(disp_w, x1 + tw + 10)

                cv2.rectangle(canvas, (x1, banner_y1), (banner_x2, banner_y2), color, -1)
                text_color = (0, 0, 0) if color in ((255, 255, 0), (0, 215, 255)) else (255, 255, 255)
                cv2.putText(
                    canvas,
                    top_label,
                    (x1 + 5, max(th + 2, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale,
                    text_color,
                    font_thick,
                    cv2.LINE_AA,
                )

        # 2. Render Compact Telemetry Header Panel
        panel_margin = 10
        panel_w = disp_w - (2 * panel_margin)
        panel_h = 182 if lane_summary is not None else (162 if rider_summary is not None else (144 if scene_summary is not None else 115))
        p_x1, p_y1 = panel_margin, panel_margin
        p_x2, p_y2 = p_x1 + panel_w, p_y1 + panel_h

        # Semi-transparent dark overlay for top HUD
        overlay = canvas.copy()
        cv2.rectangle(overlay, (p_x1, p_y1), (p_x2, p_y2), (15, 15, 15), -1)
        cv2.addWeighted(overlay, 0.75, canvas, 0.25, 0, canvas)
        cv2.rectangle(canvas, (p_x1, p_y1), (p_x2, p_y2), (0, 255, 0), 1)

        # Telemetry Text Lines
        t_font = cv2.FONT_HERSHEY_SIMPLEX
        t_scale_title = max(0.48, disp_w / 800.0)
        t_scale_body = max(0.38, disp_w / 1000.0)

        # Header Title (Updated to Milestone 6)
        cv2.putText(canvas, "RIDER ASSISTANCE AI - MILESTONE 6", (p_x1 + 10, p_y1 + 22), t_font, t_scale_title, (0, 255, 120), 2, cv2.LINE_AA)

        # Performance & System Line
        perf_text = f"FPS: {fps:.1f} | Latency: {inference_ms:.1f}ms | Device: {device.upper()}"
        if active_tracks is not None:
            perf_text += f" | Tracks: {active_tracks}"
        cv2.putText(canvas, perf_info_clean(perf_text), (p_x1 + 10, p_y1 + 43), t_font, t_scale_body, (255, 255, 255), 1, cv2.LINE_AA)

        # Model & Tracker Line
        if tracker_name:
            model_line = f"Model: {model_name} | Tracker: {tracker_name}"
        else:
            model_line = f"Model: {model_name} (Detection Only)"
        cv2.putText(canvas, model_line, (p_x1 + 10, p_y1 + 63), t_font, t_scale_body, (0, 215, 255), 1, cv2.LINE_AA)

        line_y = 83
        if lane_summary is not None:
            # Lane Understanding Line (Milestone 6)
            if lane_summary.total_lanes == 0 or lane_summary.lane_confidence == "UNKNOWN":
                lane_line = "Lanes: UNKNOWN | Ego: UNKNOWN | Road: UNKNOWN"
            elif lane_summary.ego_lane in ("UNKNOWN", "OFF_LANE") or lane_summary.ego_lane.startswith("TRANSITION"):
                lane_line = f"Lanes: {lane_summary.total_lanes} ({lane_summary.lane_confidence}) | Ego: {lane_summary.ego_lane} | Road: {lane_summary.road_curvature}"
            else:
                lane_line = f"Lanes: {lane_summary.total_lanes} ({lane_summary.lane_confidence}) | Ego: {lane_summary.ego_lane} (Offset: {lane_summary.ego_lateral_offset:+0.2f}) | Road: {lane_summary.road_curvature}"
            cv2.putText(canvas, lane_line, (p_x1 + 10, p_y1 + line_y), t_font, t_scale_body, (120, 255, 120), 1, cv2.LINE_AA)
            line_y += 19

        if rider_summary is not None:
            # Rider Entity Association Line
            rider_line = f"Riders: {rider_summary.total_riders} (High:{rider_summary.high_confidence_riders} Med:{rider_summary.medium_confidence_riders}) | Solo: P:{rider_summary.unassociated_persons} M:{rider_summary.unassociated_motorcycles}"
            cv2.putText(canvas, rider_line, (p_x1 + 10, p_y1 + line_y), t_font, t_scale_body, (0, 255, 180), 1, cv2.LINE_AA)
            line_y += 19

        if scene_summary is not None:
            # Spatial & Distance Category Line
            spat_line = f"Dist: Near:{scene_summary.near_count} Med:{scene_summary.medium_count} Far:{scene_summary.far_count} | Zones: L:{scene_summary.left_count} C:{scene_summary.center_count} R:{scene_summary.right_count}"
            cv2.putText(canvas, spat_line, (p_x1 + 10, p_y1 + line_y), t_font, t_scale_body, (255, 255, 100), 1, cv2.LINE_AA)
            line_y += 19

            # Motion Dynamics Line
            mot_line = f"Motion: Appr:{scene_summary.approaching_count} Stable:{scene_summary.stable_count} Away:{scene_summary.moving_away_count} Unk:{scene_summary.unknown_count}"
            cv2.putText(canvas, mot_line, (p_x1 + 10, p_y1 + line_y), t_font, t_scale_body, (100, 255, 255), 1, cv2.LINE_AA)
            line_y += 19

            # Detection / Tracking Breakdown Line
            if counts:
                counts_str = " | ".join([f"{k.capitalize()}s: {v}" for k, v in counts.items()])
            else:
                counts_str = "No targets in view"
            cv2.putText(canvas, f"Objects: {counts_str}", (p_x1 + 10, p_y1 + line_y), t_font, t_scale_body, (200, 200, 200), 1, cv2.LINE_AA)
            line_y += 15

            # Exit Instruction Line
            cv2.putText(canvas, "[Q] Quit | [ESC] Exit", (p_x1 + 10, p_y1 + line_y), t_font, t_scale_body - 0.04, (160, 160, 160), 1, cv2.LINE_AA)
        else:
            if counts:
                counts_str = " | ".join([f"{k.capitalize()}s: {v}" for k, v in counts.items()])
            else:
                counts_str = "No targets in view"
            cv2.putText(canvas, f"Detections: {counts_str}", (p_x1 + 10, p_y1 + 85), t_font, t_scale_body, (255, 255, 0), 1, cv2.LINE_AA)
            cv2.putText(canvas, "[Q] Quit | [ESC] Exit", (p_x1 + 10, p_y1 + 107), t_font, t_scale_body - 0.03, (180, 180, 180), 1, cv2.LINE_AA)

        return canvas


def perf_info_clean(text: str) -> str:
    return text


def main():
    # Import VideoInputProcessor from Milestone 1 module
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    from video_input import VideoInputProcessor

    parser = argparse.ArgumentParser(description="Milestone 6 AI Vehicle Detection, Tracking, Scene Understanding, Rider Association & Lane Understanding Pipeline")
    parser.add_argument("--video", type=str, default=str(DEFAULT_VIDEO_PATH), help="Path to input video file")
    parser.add_argument("--model", type=str, default="yolo26n.pt", help="YOLO model weights name (default: yolo26n.pt)")
    parser.add_argument("--imgsz", type=int, default=None, help="Inference resolution size (default: 1280 for CUDA, 640 for CPU fallback)")
    parser.add_argument("--conf", type=float, default=0.35, help="Confidence threshold (default: 0.35)")
    parser.add_argument("--headless", action="store_true", help="Run pipeline in headless mode without GUI window")
    parser.add_argument("--max-frames", type=int, default=0, help="Limit maximum frames to process (0 for full video)")
    parser.add_argument("--device", type=str, default=None, help="Explicit device override ('cpu' or 'cuda:0')")
    parser.add_argument("--detect-only", action="store_true", help="Run detection only without tracking (Milestone 2 baseline)")
    parser.add_argument("--tracker", type=str, default="bytetrack.yaml", help="Tracker config (default: bytetrack.yaml)")
    parser.add_argument("--render-lane-y-min", type=float, default=0.58, help="Top horizon cutoff for lane boundary rendering (default: 0.58)")

    args = parser.parse_args()

    # Step 1: Initialize Video Input Stream
    video_processor = VideoInputProcessor(Path(args.video))
    if not video_processor.open_stream():
        logger.error("Failed to open input video stream.")
        sys.exit(1)

    # Step 2: Initialize Object Detector
    detector = ObjectDetector(
        model_name=args.model,
        device=args.device,
        conf_threshold=args.conf,
    )

    # Determine runtime inference resolution (explicit CLI override takes priority)
    if args.imgsz is not None:
        effective_imgsz = args.imgsz
        logger.info(f"Inference resolution explicitly set via CLI: imgsz={effective_imgsz}")
    else:
        effective_imgsz = detector.default_imgsz
        logger.info(f"Automatic resolution selection: imgsz={effective_imgsz} (device: {detector.device})")

    # Step 3: Initialize Tracker, Scene Analyzer, Rider Engine & Lane Analyzer (Milestone 6 default) or pure Detector (Milestone 2 regression)
    tracker = None
    tracker_name = None
    scene_analyzer = None
    rider_engine = None
    lane_analyzer = None
    if not args.detect_only:
        from vision.tracker import ObjectTracker
        from traffic.scene_analyzer import SceneAnalyzer
        from traffic.rider_association import RiderAssociationEngine
        from traffic.lane_analyzer import LaneAnalyzer
        tracker = ObjectTracker(detector=detector, tracker_type=args.tracker)
        tracker_name = "ByteTrack" if "bytetrack" in args.tracker.lower() else "BoT-SORT"
        scene_analyzer = SceneAnalyzer()
        rider_engine = RiderAssociationEngine()
        lane_analyzer = LaneAnalyzer()
        logger.info(f"Multi-Object Tracking, Scene Understanding, Rider Association & Lane Understanding active: using {tracker_name}.")
    else:
        logger.info("Running in detect-only mode (tracking, association, and lane analysis disabled).")

    # Step 4: Run CUDA warm-up if running on GPU before processing production frames
    if "cuda" in str(detector.device).lower():
        if tracker is not None:
            tracker.warmup(imgsz=effective_imgsz, num_frames=3)
        else:
            detector.warmup(imgsz=effective_imgsz, num_frames=3)

    window_name = "Rider Assistance AI - Lane Understanding (Milestone 6)"
    display_h = 800
    display_w = int(video_processor.width * (display_h / video_processor.height)) if video_processor.height > 0 else 450
    native_shape = (video_processor.height, video_processor.width)

    if not args.headless:
        # Pre-initialize GUI window and pump Win32 event queue before starting inference
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, display_w, display_h)
        cv2.waitKey(10)  # Initial event pump to create and display Win32 window handle

    frame_count = 0
    total_processing_time = 0.0

    try:
        while True:
            ret, frame = video_processor.cap.read()
            if not ret:
                logger.info("Reached end of video stream.")
                break

            frame_count += 1
            timestamp = (frame_count / video_processor.fps) if video_processor.fps > 0 else 0.0

            if "cuda" in str(detector.device).lower():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            
            # Step 5: Run AI Detection, Tracking, Scene Understanding, Rider Association & Lane Understanding
            scene_summary = None
            rider_entities = None
            rider_summary = None
            lanes = None
            lane_boundaries = None
            lane_summary = None
            object_lane_map = None

            if tracker is not None:
                tracked_objs = tracker.track(
                    frame=frame,
                    frame_index=frame_count,
                    timestamp=timestamp,
                    imgsz=effective_imgsz,
                )
                if scene_analyzer is not None:
                    objects_to_render, scene_summary = scene_analyzer.analyze(
                        tracked_objects=tracked_objs,
                        frame_shape=native_shape,
                        frame_index=frame_count,
                        timestamp=timestamp,
                    )
                else:
                    objects_to_render = tracked_objs

                if rider_engine is not None and isinstance(objects_to_render, list):
                    rider_entities, rider_summary = rider_engine.associate(
                        scene_objects=objects_to_render,
                        frame_shape=native_shape,
                        frame_index=frame_count,
                        timestamp=timestamp,
                    )

                if lane_analyzer is not None:
                    lanes, lane_boundaries, lane_summary, object_lane_map = lane_analyzer.analyze(
                        frame=frame,
                        scene_objects=objects_to_render if isinstance(objects_to_render, list) else None,
                        rider_entities=rider_entities,
                        frame_shape=native_shape,
                        frame_index=frame_count,
                        timestamp=timestamp,
                    )

                active_tracks_count = len(objects_to_render)
            else:
                objects_to_render = detector.detect(frame, imgsz=effective_imgsz)
                active_tracks_count = None
            
            if "cuda" in str(detector.device).lower():
                torch.cuda.synchronize()
            t_proc = (time.perf_counter() - t0) * 1000.0  # ms
            total_processing_time += t_proc

            fps = 1000.0 / t_proc if t_proc > 0 else 0.0

            if not args.headless:
                # Step 6: Resize separate raw frame specifically for GUI display preserving aspect ratio
                raw_display = cv2.resize(frame, (display_w, display_h), interpolation=cv2.INTER_LINEAR)

                # Step 7: Render crisp, dynamically scaled HUD and bounding boxes directly onto display frame
                display_frame = HUDVisualizer.render(
                    display_frame=raw_display,
                    detections=objects_to_render,
                    native_shape=native_shape,
                    fps=fps,
                    inference_ms=t_proc,
                    model_name=detector.model_name,
                    device=detector.device,
                    tracker_name=tracker_name,
                    active_tracks=active_tracks_count,
                    scene_summary=scene_summary,
                    rider_entities=rider_entities,
                    rider_summary=rider_summary,
                    lane_summary=lane_summary,
                    road_lanes=lanes,
                    lane_boundaries=lane_boundaries,
                    object_lane_map=object_lane_map,
                    render_lane_y_min=args.render_lane_y_min,
                )

                cv2.imshow(window_name, display_frame)

                # Step 8: Pump Win32 events and check for exit keypress ('Q', 'q', ESC)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord('q'), ord('Q'), 27):
                    logger.info("User requested exit via 'Q' key press.")
                    break

            if args.max_frames > 0 and frame_count >= args.max_frames:
                logger.info(f"Reached max frame limit ({args.max_frames} frames).")
                break

    except Exception as e:
        logger.error(f"Error during processing loop: {e}")
    finally:
        video_processor.close()

    avg_ms = total_processing_time / frame_count if frame_count > 0 else 0
    avg_fps = 1000.0 / avg_ms if avg_ms > 0 else 0
    mode_str = f"Detection + {tracker_name} + SceneAnalyzer + RiderAssociation + LaneAnalyzer" if tracker_name else "Detection Only"
    logger.info(f"Pipeline completed ({mode_str}). Frames: {frame_count} | Avg Latency: {avg_ms:.2f}ms ({avg_fps:.1f} FPS)")


if __name__ == "__main__":
    main()
