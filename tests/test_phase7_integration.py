"""
Phase 7 Integration & Regression Tests.

Validates:
- CPU-only ONNX Runtime execution (`CPUExecutionProvider` only, no `CUDAExecutionProvider`).
- INT8 & FP32 ONNX inference correctness, shapes, finite outputs, and 4-class mapping.
- Unchanged Phase 3.1 `ObjectTracker` + `TemporalTrackSmoother` compatibility & ID continuity.
- `CompactHUDRenderer` and `AsyncVideoRecorder` bounded backpressure, error surfacing,
  clean thread shutdown, exact frame count consistency, and MP4 readability.
"""

import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock

import cv2
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from deploy_phase7 import verify_recorded_video
from vision.onnx_adapter import FOUR_CLASS_NAMES, ONNXRuntimeDetector, letterbox_bgr
from vision.recorder import AsyncVideoRecorder, CompactHUDRenderer
from vision.tracker import ObjectTracker

INT8_PATH = PROJECT_ROOT / "models" / "phase6_exports" / "yolo26n_phase5_1_int8_qop.onnx"
FP32_PATH = PROJECT_ROOT / "models" / "phase6_exports" / "yolo26n_phase5_1_fp32.onnx"
SAMPLE_VAL_IMGS = sorted((PROJECT_ROOT / "dataset_phase4" / "images" / "val").glob("*.jpg"))


class TestONNXRuntimeIntegration(unittest.TestCase):
    def test_letterbox_shape_and_normalization(self):
        img = np.full((1080, 1920, 3), 128, dtype=np.uint8)
        tensor, pad_hw = letterbox_bgr(img, (640, 640))
        self.assertEqual(tensor.shape, (1, 3, 640, 640))
        self.assertEqual(tensor.dtype, np.float32)
        self.assertEqual(pad_hw, (640, 640))
        self.assertGreaterEqual(float(tensor.min()), 0.0)
        self.assertLessEqual(float(tensor.max()), 1.0)

    @unittest.skipUnless(INT8_PATH.exists(), "Requires local INT8 ONNX model under models/phase6_exports/")
    def test_int8_cpu_provider_and_class_mapping(self):
        self.assertTrue(INT8_PATH.exists(), f"Missing INT8 ONNX: {INT8_PATH}")
        det = ONNXRuntimeDetector(INT8_PATH, conf_threshold=0.25)
        self.assertEqual(det.device, "cpu")
        providers = det.session.get_providers()
        self.assertEqual(providers, ["CPUExecutionProvider"])
        self.assertNotIn("CUDAExecutionProvider", providers)
        self.assertEqual(det.input_shape, (1, 3, 640, 640))
        self.assertEqual(det.output_shape, (1, 8, 8400))
        self.assertEqual(det.target_classes, FOUR_CLASS_NAMES)
        self.assertEqual(det.target_classes, {0: "person", 1: "car", 2: "motorcycle", 3: "truck"})

    @unittest.skipUnless(INT8_PATH.exists() and FP32_PATH.exists() and bool(SAMPLE_VAL_IMGS), "Requires ONNX models and val sample image")
    def test_int8_and_fp32_inference_outputs_valid(self):
        self.assertTrue(SAMPLE_VAL_IMGS, "Need sample val image for ONNX correctness check")
        sample = cv2.imread(str(SAMPLE_VAL_IMGS[0]))
        self.assertIsNotNone(sample)
        ih, iw = sample.shape[:2]

        det_int8 = ONNXRuntimeDetector(INT8_PATH, conf_threshold=0.25)
        det_fp32 = ONNXRuntimeDetector(FP32_PATH, conf_threshold=0.25)

        out_int8 = det_int8.detect(sample, imgsz=640)
        out_fp32 = det_fp32.detect(sample, imgsz=640)

        self.assertGreater(len(out_fp32), 0)
        self.assertGreater(len(out_int8), 0)

        for d in out_int8 + out_fp32:
            self.assertIn(d.class_id, FOUR_CLASS_NAMES)
            self.assertEqual(d.class_name, FOUR_CLASS_NAMES[d.class_id])
            self.assertGreaterEqual(d.confidence, 0.25)
            self.assertLessEqual(d.confidence, 1.0)
            x1, y1, x2, y2 = d.bbox
            self.assertGreaterEqual(x1, 0)
            self.assertGreaterEqual(y1, 0)
            self.assertLessEqual(x2, iw)
            self.assertLessEqual(y2, ih)
            self.assertGreater(x2, x1)
            self.assertGreater(y2, y1)

    @unittest.skipUnless(INT8_PATH.exists() and bool(SAMPLE_VAL_IMGS), "Requires INT8 ONNX model and val sample image")
    def test_tracker_compatibility_and_id_continuity(self):
        det = ONNXRuntimeDetector(INT8_PATH, conf_threshold=0.25)
        trk = ObjectTracker(
            detector=det,
            tracker_type="bytetrack.yaml",
            smooth_alpha=0.45,
            holdover_frames=2,
            low_conf_recovery=True,
        )
        base_img = cv2.imread(str(SAMPLE_VAL_IMGS[0]))
        # Feed 5 consecutive shifted frames to test persistent ByteTrack IDs + TemporalTrackSmoother
        seen_ids_per_frame = []
        for idx in range(1, 6):
            shifted = np.roll(base_img, shift=idx * 2, axis=1)
            objs = trk.track(shifted, frame_index=idx, timestamp=idx * 0.04, imgsz=640)
            seen_ids_per_frame.append({o.track_id for o in objs})
            for o in objs:
                self.assertIn(o.class_id, FOUR_CLASS_NAMES)
                self.assertEqual(o.class_name, FOUR_CLASS_NAMES[o.class_id])

        self.assertTrue(seen_ids_per_frame[-1], "Expected tracked objects across consecutive frames")
        overlap = seen_ids_per_frame[0] & seen_ids_per_frame[-1]
        self.assertGreater(len(overlap), 0, "Expected persistent track ID continuity across frames")

        trk.reset()
        self.assertEqual(trk.total_unique_tracks, 0)


class TestAsyncRecordingAndHUD(unittest.TestCase):
    @unittest.skipUnless(INT8_PATH.exists() and bool(SAMPLE_VAL_IMGS), "Requires INT8 ONNX model and val sample image")
    def test_compact_hud_render_preserves_shape(self):
        det = ONNXRuntimeDetector(INT8_PATH, conf_threshold=0.25)
        trk = ObjectTracker(detector=det, smooth_alpha=0.45, holdover_frames=2, low_conf_recovery=True)
        img = cv2.imread(str(SAMPLE_VAL_IMGS[0]))
        proc = cv2.resize(img, (640, 360))
        objs = trk.track(proc, frame_index=1, timestamp=0.04, imgsz=640)
        rendered = CompactHUDRenderer.render(
            display_frame=proc,
            detections=objs,
            native_shape=proc.shape[:2],
            fps=25.0,
            inference_ms=40.0,
            model_name=det.model_name,
            device="cpu",
        )
        self.assertEqual(rendered.shape, proc.shape)
        self.assertEqual(rendered.dtype, np.uint8)

    def test_async_recorder_backpressure_and_exact_frame_count(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out_mp4 = Path(tmpdir) / "test_out.mp4"
            n_frames = 24
            rec = AsyncVideoRecorder(out_mp4, fps=25.0, frame_size=(320, 240), codec="mp4v", queue_size=4)
            for i in range(n_frames):
                frame = np.full((240, 320, 3), (i * 10) % 255, dtype=np.uint8)
                cv2.putText(frame, f"F{i}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
                rec.write(frame)
            stats = rec.close()
            self.assertEqual(stats["frames_submitted"], n_frames)
            self.assertEqual(stats["frames_written"], n_frames)

            actual, dims, size_mb = verify_recorded_video(out_mp4, expected_frames=n_frames)
            self.assertEqual(actual, n_frames)
            self.assertEqual(dims, (320, 240))
            self.assertGreater(size_mb, 0.0)

    def test_async_recorder_surfaces_worker_exception(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out_mp4 = Path(tmpdir) / "bad_out.mp4"
            rec = AsyncVideoRecorder(out_mp4, fps=25.0, frame_size=(320, 240), codec="mp4v", queue_size=2)
            # Replace writer with failing mock or pass mismatched dimensions
            bad_frame = np.zeros((120, 160, 3), dtype=np.uint8)
            rec.write(bad_frame)
            time.sleep(0.1)
            with self.assertRaises(RuntimeError):
                rec.close()


if __name__ == "__main__":
    unittest.main()
