"""
Phase 7: Explicit ONNX Runtime CPU Detector Adapter & ByteTrack Integration.

Provides a dedicated ONNX Runtime inference adapter (`ONNXRuntimeDetector`) that:
- Enforces `CPUExecutionProvider` exclusively (verifying `CUDAExecutionProvider` is absent).
- Executes aspect-ratio-preserving letterbox preprocessing (`640x640`, NCHW float32).
- Validates input/output tensor shapes and guards against NaN/Inf outputs.
- Applies confidence thresholding, class filtering, NMS, and coordinate scaling.
- Exposes a `.model.track(...)` & `.model.predictor.trackers` shim so the existing
  Phase 3.1 `ObjectTracker` (`src/vision/tracker.py`) and `TemporalTrackSmoother`
  operate completely unchanged.
"""

import ast
import logging
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort
import torch
from torchvision.ops import nms as tv_nms
from ultralytics.engine.results import Boxes, Results
from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.utils import YAML
from ultralytics.utils.checks import check_yaml
from ultralytics.utils.ops import scale_boxes

from vision.detector import Detection

logger = logging.getLogger("ONNXRuntimeDetector")

FOUR_CLASS_NAMES: Dict[int, str] = {
    0: "person",
    1: "car",
    2: "motorcycle",
    3: "truck",
}

COCO_ROAD_CLASSES: Dict[int, str] = {
    0: "person",
    2: "car",
    3: "motorcycle",
    7: "truck",
}


def letterbox_bgr(
    image: np.ndarray,
    new_shape: Tuple[int, int] = (640, 640),
    pad_value: int = 114,
) -> Tuple[np.ndarray, Tuple[int, int]]:
    """Resizes and pads a BGR image to `new_shape` (H, W) preserving aspect ratio."""
    src_h, src_w = image.shape[:2]
    target_h, target_w = new_shape
    scale = min(target_h / max(1, src_h), target_w / max(1, src_w))
    resized_w = max(1, int(round(src_w * scale)))
    resized_h = max(1, int(round(src_h * scale)))

    if (src_w, src_h) != (resized_w, resized_h):
        resized = cv2.resize(image, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)
    else:
        resized = image

    dw = (target_w - resized_w) / 2.0
    dh = (target_h - resized_h) / 2.0
    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))

    padded = cv2.copyMakeBorder(
        resized,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=(pad_value, pad_value, pad_value),
    )
    if padded.shape[:2] != (target_h, target_w):
        padded = cv2.resize(padded, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

    # BGR -> RGB, HWC -> NCHW float32 in [0.0, 1.0]
    rgb = padded[:, :, ::-1].transpose(2, 0, 1)
    tensor = np.ascontiguousarray(rgb, dtype=np.float32) / 255.0
    return tensor[None, ...], (target_h, target_w)


class _ONNXPredictorShim:
    """Minimal predictor shim exposing `.trackers` for `ObjectTracker.reset()`."""

    def __init__(self) -> None:
        self.trackers: List[BYTETracker] = []


class _ONNXModelTrackAdapter:
    """
    Provides `.names`, `.predictor`, `.predict(...)`, and `.track(...)` compatible with
    the Phase 3.1 `ObjectTracker` (`src/vision/tracker.py`) without modifying `tracker.py`.
    """

    def __init__(self, detector: "ONNXRuntimeDetector", tracker_cfg: str = "bytetrack.yaml") -> None:
        self._det = detector
        self.names: Dict[int, str] = dict(detector.model_names)
        self.predictor = _ONNXPredictorShim()
        self._tracker_cfg = tracker_cfg
        self._tracker: Optional[BYTETracker] = None

    def _ensure_tracker(self, tracker_cfg: str) -> BYTETracker:
        if self._tracker is None or tracker_cfg != self._tracker_cfg:
            self._tracker_cfg = tracker_cfg
            cfg_dict = YAML.load(check_yaml(tracker_cfg))
            args = SimpleNamespace(**cfg_dict)
            self._tracker = BYTETracker(args, frame_rate=30) if "frame_rate" in BYTETracker.__init__.__code__.co_varnames else BYTETracker(args)
            self.predictor.trackers = [self._tracker]
        return self._tracker

    def predict(
        self,
        source: np.ndarray,
        device: str = "cpu",
        imgsz: int = 640,
        conf: float = 0.35,
        iou: float = 0.70,
        classes: Optional[List[int]] = None,
        max_det: int = 300,
        verbose: bool = False,
    ) -> List[Results]:
        boxes_tensor = self._det._infer_boxes_tensor(
            frame=source,
            imgsz=imgsz,
            conf=conf,
            iou=iou,
            classes=classes,
            max_det=max_det,
        )
        res = Results(orig_img=source, path="", names=self.names, boxes=boxes_tensor)
        return [res]

    def track(
        self,
        source: np.ndarray,
        persist: bool = True,
        tracker: str = "bytetrack.yaml",
        device: str = "cpu",
        imgsz: int = 640,
        conf: float = 0.35,
        iou: float = 0.70,
        classes: Optional[List[int]] = None,
        max_det: int = 300,
        verbose: bool = False,
    ) -> List[Results]:
        trk = self._ensure_tracker(tracker)
        if not persist:
            trk.reset()

        boxes_tensor = self._det._infer_boxes_tensor(
            frame=source,
            imgsz=imgsz,
            conf=conf,
            iou=iou,
            classes=classes,
            max_det=max_det,
        )
        res = Results(orig_img=source, path="", names=self.names, boxes=boxes_tensor)

        if res.boxes is not None and len(res.boxes) > 0:
            det_boxes = res.boxes.cpu().numpy()
            tracks = trk.update(det_boxes, source)
            if len(tracks) > 0:
                tracked_tensor = torch.as_tensor(tracks[:, :-1], dtype=torch.float32)
                res.update(boxes=tracked_tensor)
            else:
                res.update(boxes=torch.zeros((0, 6), dtype=torch.float32))
        else:
            # Advance ByteTrack with empty detections so lost-track age progresses accurately
            empty_boxes = Boxes(torch.zeros((0, 6), dtype=torch.float32), source.shape[:2])
            trk.update(empty_boxes.cpu().numpy(), source)
            res.update(boxes=torch.zeros((0, 6), dtype=torch.float32))

        return [res]


class ONNXRuntimeDetector:
    """
    CPU-only ONNX Runtime object detector compatible with Phase 3.1 `ObjectTracker`
    and `HUDVisualizer`.
    """

    def __init__(
        self,
        model_path: str | Path,
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.70,
        max_det: int = 300,
        intra_op_threads: int = 4,
        inter_op_threads: int = 1,
        target_classes: Optional[Dict[int, str]] = None,
        allow_spinning: bool = False,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"ONNX model not found: {self.model_path}")

        self.model_name = self.model_path.name
        self.device = "cpu"
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)
        self.max_det = int(max_det)
        self.allow_spinning = bool(allow_spinning)

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_opts.intra_op_num_threads = int(intra_op_threads)
        sess_opts.inter_op_num_threads = int(inter_op_threads)
        if not self.allow_spinning:
            sess_opts.add_session_config_entry("session.intra_op.allow_spinning", "0")

        t0 = time.perf_counter()
        self.session = ort.InferenceSession(
            str(self.model_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self.load_time_ms = (time.perf_counter() - t0) * 1000.0

        active_providers = self.session.get_providers()
        if "CPUExecutionProvider" not in active_providers or "CUDAExecutionProvider" in active_providers:
            raise RuntimeError(f"Invalid ORT execution providers (expected CPU-only): {active_providers}")

        in_meta = self.session.get_inputs()[0]
        out_meta = self.session.get_outputs()[0]
        self.input_name = in_meta.name
        self.output_name = out_meta.name
        self.input_shape = tuple(int(d) if isinstance(d, int) else 640 for d in in_meta.shape)
        self.output_shape = tuple(int(d) if isinstance(d, int) else -1 for d in out_meta.shape)

        if len(self.input_shape) != 4 or self.input_shape[0] != 1 or self.input_shape[1] != 3:
            raise ValueError(f"Unexpected ONNX input shape {self.input_shape}; expected (1, 3, H, W)")
        if len(self.output_shape) != 3 or self.output_shape[0] != 1 or self.output_shape[1] <= 4:
            raise ValueError(f"Unexpected ONNX output shape {self.output_shape}; expected (1, 4+nc, anchors)")

        self.imgsz_hw = (self.input_shape[2], self.input_shape[3])
        self.nc = self.output_shape[1] - 4

        meta = self.session.get_modelmeta().custom_metadata_map
        if "names" in meta:
            parsed_names = ast.literal_eval(meta["names"])
            self.model_names: Dict[int, str] = {int(k): str(v) for k, v in parsed_names.items()}
        elif self.nc == 4:
            self.model_names = dict(FOUR_CLASS_NAMES)
        else:
            self.model_names = {i: f"class_{i}" for i in range(self.nc)}

        if target_classes is not None:
            self.target_classes = dict(target_classes)
        elif self.nc == 4:
            self.target_classes = dict(FOUR_CLASS_NAMES)
        else:
            self.target_classes = dict(COCO_ROAD_CLASSES)

        self._lb_buf = np.full(
            (1, 3, self.imgsz_hw[0], self.imgsz_hw[1]),
            np.float32(114.0 / 255.0),
            dtype=np.float32,
        )
        self._last_lb_src_hw: Optional[Tuple[int, int]] = None
        self._lb_geom_cache: Dict[Tuple[int, int], Optional[Tuple[int, int, int, int]]] = {}

        self.model = _ONNXModelTrackAdapter(self)
        logger.info(
            f"Loaded ONNX model '{self.model_name}' (nc={self.nc}, in={self.input_shape}, "
            f"out={self.output_shape}, providers={active_providers}, "
            f"threads={intra_op_threads}, allow_spinning={self.allow_spinning}, load={self.load_time_ms:.1f}ms)"
        )

    @property
    def default_imgsz(self) -> int:
        return int(self.imgsz_hw[0])

    def warmup(self, imgsz: Optional[int] = None, num_frames: int = 3) -> None:
        h, w = (imgsz, imgsz) if imgsz is not None else self.imgsz_hw
        dummy = np.zeros((1, 3, h, w), dtype=np.float32)
        for _ in range(max(1, num_frames)):
            _ = self.session.run([self.output_name], {self.input_name: dummy})

    def _prepare_letterbox(self, frame: np.ndarray, target_hw: Tuple[int, int]) -> Tuple[np.ndarray, Tuple[int, int]]:
        src_h, src_w = frame.shape[:2]
        if target_hw != self.imgsz_hw:
            return letterbox_bgr(frame, new_shape=target_hw)

        src_key = (src_h, src_w)
        if src_key not in self._lb_geom_cache:
            th, tw = target_hw
            scale = min(th / max(1, src_h), tw / max(1, src_w))
            rw = max(1, int(round(src_w * scale)))
            rh = max(1, int(round(src_h * scale)))
            dw = (tw - rw) / 2.0
            dh = (th - rh) / 2.0
            top = int(round(dh - 0.1))
            bottom = int(round(dh + 0.1))
            left = int(round(dw - 0.1))
            right = int(round(dw + 0.1))
            if top + rh + bottom == th and left + rw + right == tw:
                self._lb_geom_cache[src_key] = (rw, rh, top, left)
            else:
                self._lb_geom_cache[src_key] = None

        geom = self._lb_geom_cache[src_key]
        if geom is None:
            return letterbox_bgr(frame, new_shape=target_hw)

        if self._last_lb_src_hw != src_key:
            self._lb_buf.fill(np.float32(114.0 / 255.0))
            self._last_lb_src_hw = src_key

        rw, rh, top, left = geom
        resized = frame if (src_w, src_h) == (rw, rh) else cv2.resize(frame, (rw, rh), interpolation=cv2.INTER_LINEAR)
        chw_rgb = resized[:, :, ::-1].transpose(2, 0, 1)
        np.multiply(
            chw_rgb,
            np.float32(1.0 / 255.0),
            out=self._lb_buf[0, :, top:top + rh, left:left + rw],
        )
        return self._lb_buf, target_hw

    def _infer_boxes_tensor(
        self,
        frame: np.ndarray,
        imgsz: Optional[int] = None,
        conf: Optional[float] = None,
        iou: Optional[float] = None,
        classes: Optional[List[int]] = None,
        max_det: Optional[int] = None,
    ) -> torch.Tensor:
        if frame is None or frame.size == 0:
            return torch.zeros((0, 6), dtype=torch.float32)

        target_hw = (imgsz, imgsz) if imgsz is not None else self.imgsz_hw
        if target_hw != self.imgsz_hw:
            target_hw = self.imgsz_hw  # Static ONNX input requires exact model HxW

        inp_tensor, pad_hw = self._prepare_letterbox(frame, target_hw)
        raw_out = self.session.run([self.output_name], {self.input_name: inp_tensor})[0]

        if not np.isfinite(raw_out).all():
            raise FloatingPointError(f"Non-finite (NaN/Inf) output produced by {self.model_name}")

        eff_conf = self.conf_threshold if conf is None else float(conf)
        eff_iou = self.iou_threshold if iou is None else float(iou)
        eff_max_det = self.max_det if max_det is None else int(max_det)
        eff_classes = list(self.target_classes.keys()) if classes is None else list(classes)

        # Transposed non-mutating view: (anchors, 4 + nc)
        pred = raw_out[0].T
        scores_mat = pred[:, 4:]
        cls_ids = np.argmax(scores_mat, axis=1)
        max_scores = scores_mat[np.arange(pred.shape[0]), cls_ids]

        mask = max_scores > eff_conf
        if len(eff_classes) < self.nc:
            mask &= np.isin(cls_ids, eff_classes)
        if not np.any(mask):
            return torch.zeros((0, 6), dtype=torch.float32)

        pf = pred[mask, :4]
        sc = max_scores[mask]
        cl = cls_ids[mask]

        half_w = pf[:, 2] * 0.5
        half_h = pf[:, 3] * 0.5
        boxes_np = np.column_stack((pf[:, 0] - half_w, pf[:, 1] - half_h, pf[:, 0] + half_w, pf[:, 1] + half_h))

        boxes_t = torch.from_numpy(boxes_np).to(dtype=torch.float32)
        scores_t = torch.from_numpy(sc).to(dtype=torch.float32)
        cl_t = torch.from_numpy(cl).to(dtype=torch.float32)

        # Class-aware batched NMS matching Ultralytics `non_max_suppression`
        max_wh = 7680.0
        offsets = cl_t * max_wh
        keep = tv_nms(boxes_t + offsets[:, None], scores_t, eff_iou)[:eff_max_det]
        if len(keep) == 0:
            return torch.zeros((0, 6), dtype=torch.float32)

        dets = torch.cat((boxes_t[keep], scores_t[keep, None], cl_t[keep, None]), dim=1)
        dets[:, :4] = scale_boxes(pad_hw, dets[:, :4], frame.shape[:2]).round()
        return dets

    def detect(self, frame: np.ndarray, imgsz: Optional[int] = None) -> List[Detection]:
        """Runs CPU ONNX detection on a BGR frame and returns native-pixel `Detection` items."""
        dets = self._infer_boxes_tensor(frame=frame, imgsz=imgsz)
        detections: List[Detection] = []
        for row in dets:
            x1, y1, x2, y2, conf, cls_f = row.tolist()
            cid = int(cls_f)
            cname = self.target_classes.get(cid, self.model_names.get(cid, f"class_{cid}"))
            detections.append(
                Detection(
                    class_id=cid,
                    class_name=cname,
                    confidence=float(conf),
                    bbox=(int(x1), int(y1), int(x2), int(y2)),
                )
            )
        return detections
