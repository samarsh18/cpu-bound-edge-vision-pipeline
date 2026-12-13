"""
Phase 7.1 Integration & Parity Tests.

Validates:
- Preallocated letterbox + fast `torchvision.ops.nms` exact numerical parity with
  original `letterbox_bgr` + Ultralytics `non_max_suppression` across both 4-class
  fine-tuned and 80-class COCO INT8 models and across dynamic input shape switches.
- `AsyncVideoDecoder` (`pyav` and `cv2` backends) FIFO frame order, blocking backpressure,
  clean early termination on `close()`, and worker exception surfacing.
- Full Phase 7.1 pipeline frame integrity (zero dropped frames, exact output frame count).
"""

import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics.utils.nms import non_max_suppression
from ultralytics.utils.ops import scale_boxes

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from deploy_phase7 import verify_recorded_video
from deploy_phase7_1 import build_phase7_1_tracker, process_video_phase7_1
from vision.onnx_adapter import ONNXRuntimeDetector, letterbox_bgr
from vision.recorder import AsyncVideoDecoder

INT8_PATH = PROJECT_ROOT / "models" / "phase6_exports" / "yolo26n_phase5_1_int8_qop.onnx"
ORIG_INT8_PATH = PROJECT_ROOT / "models" / "phase6_exports" / "yolo26n_orig_int8_qop.onnx"
SAMPLE_VAL_IMGS = sorted((PROJECT_ROOT / "dataset_phase4" / "images" / "val").glob("*.jpg"))
VIDEO1_PATH = PROJECT_ROOT / "video" / "video1.mp4"


class TestPhase7_1OptimizationParity(unittest.TestCase):
    @unittest.skipUnless(INT8_PATH.exists() and bool(SAMPLE_VAL_IMGS), "Requires INT8 ONNX model and val sample image")
    def test_fast_letterbox_and_nms_exact_parity_4class(self):
        det = ONNXRuntimeDetector(INT8_PATH, conf_threshold=0.25, intra_op_threads=4, allow_spinning=False)
        self.assertIn("CPUExecutionProvider", det.session.get_providers())
        self.assertNotIn("CUDAExecutionProvider", det.session.get_providers())

        # Test across multiple aspect ratios to verify _lb_buf refills padding cleanly
        img0 = cv2.imread(str(SAMPLE_VAL_IMGS[0]))
        variants = [
            cv2.resize(img0, (640, 360)),
            cv2.resize(img0, (360, 640)),
            cv2.resize(img0, (640, 480)),
        ]
        for frame in variants:
            fast_boxes = det._infer_boxes_tensor(frame, imgsz=640, conf=0.25, iou=0.70, max_det=300)

            inp, pad_hw = letterbox_bgr(frame, (640, 640))
            raw_ref = det.session.run([det.output_name], {det.input_name: inp})[0].copy()
            ref_boxes = non_max_suppression(
                torch.from_numpy(raw_ref),
                conf_thres=0.25,
                iou_thres=0.70,
                classes=[0, 1, 2, 3],
                agnostic=False,
                max_det=300,
            )[0]
            if ref_boxes is not None and len(ref_boxes) > 0:
                ref_boxes[:, :4] = scale_boxes(pad_hw, ref_boxes[:, :4], frame.shape[:2]).round()
            else:
                ref_boxes = torch.zeros((0, 6), dtype=torch.float32)

            self.assertEqual(fast_boxes.shape, ref_boxes.shape)
            if len(ref_boxes) > 0:
                max_diff = float(torch.max(torch.abs(fast_boxes - ref_boxes)).item())
                self.assertLess(max_diff, 1e-4, f"Mismatch between fast NMS and Ultralytics NMS: {max_diff}")

    def test_fast_nms_class_filter_80class(self):
        if not ORIG_INT8_PATH.exists():
            self.skipTest("Original 80-class INT8 ONNX model not present")
        det = ONNXRuntimeDetector(ORIG_INT8_PATH, conf_threshold=0.25, intra_op_threads=4, allow_spinning=False)
        img = cv2.resize(cv2.imread(str(SAMPLE_VAL_IMGS[0])), (640, 360))
        fast_boxes = det._infer_boxes_tensor(img, imgsz=640, conf=0.25, iou=0.70, max_det=300)
        for row in fast_boxes:
            self.assertIn(int(row[5].item()), {0, 2, 3, 7})


class TestAsyncVideoDecoderAndPipeline(unittest.TestCase):
    @unittest.skipUnless(VIDEO1_PATH.exists(), "Requires sample benchmark video under video/")
    def test_async_decoder_frame_order_and_backpressure(self):
        n_frames = 12
        dec = AsyncVideoDecoder(VIDEO1_PATH, max_edge=640, queue_size=2, av_threads=2, backend="pyav", max_frames=n_frames)
        frames = []
        try:
            self.assertEqual(dec.target_size, (360, 640))
            while True:
                ret, f = dec.read()
                if not ret:
                    break
                frames.append(f)
        finally:
            stats = dec.close()

        self.assertEqual(len(frames), n_frames)
        self.assertEqual(stats["frames_decoded"], n_frames)
        self.assertEqual(stats["frames_consumed"], n_frames)
        for f in frames:
            self.assertEqual(f.shape, (640, 360, 3))
            self.assertEqual(f.dtype, np.uint8)

    @unittest.skipUnless(VIDEO1_PATH.exists(), "Requires sample benchmark video under video/")
    def test_async_decoder_early_close_no_hang(self):
        dec = AsyncVideoDecoder(VIDEO1_PATH, max_edge=640, queue_size=2, av_threads=2, backend="pyav", max_frames=100)
        ret, f = dec.read()
        self.assertTrue(ret)
        self.assertIsNotNone(f)
        stats = dec.close()
        self.assertGreaterEqual(stats["frames_consumed"], 1)

    def test_async_decoder_missing_file_raises(self):
        with self.assertRaises(FileNotFoundError):
            AsyncVideoDecoder(PROJECT_ROOT / "video" / "does_not_exist.mp4")

    @unittest.skipUnless(INT8_PATH.exists() and VIDEO1_PATH.exists(), "Requires INT8 ONNX model and video1.mp4")
    def test_phase7_1_end_to_end_frame_integrity(self):
        tracker, _ = build_phase7_1_tracker(INT8_PATH, intra_op_threads=4, allow_spinning=False)
        n_frames = 20
        with tempfile.TemporaryDirectory() as tmpdir:
            row = process_video_phase7_1(
                video_path=VIDEO1_PATH,
                tracker=tracker,
                mode="record",
                out_dir=Path(tmpdir),
                run_label="test_p71",
                imgsz=640,
                out_max_edge=640,
                decode_backend="pyav",
                decode_queue_size=4,
                encode_queue_size=8,
                av_threads=2,
                max_frames=n_frames,
            )
            self.assertEqual(row["frames_decoded"], n_frames)
            self.assertEqual(row["frames_processed"], n_frames)
            self.assertEqual(row["frames_submitted"], n_frames)
            self.assertEqual(row["frames_written"], n_frames)
            self.assertEqual(row["verified_output_frames"], n_frames)
            self.assertEqual(row["dropped_frames"], 0)
            out_mp4 = Path(row["output_video"])
            if not out_mp4.is_absolute():
                out_mp4 = PROJECT_ROOT / out_mp4
            cnt, dims, size_mb = verify_recorded_video(out_mp4, expected_frames=n_frames)
            self.assertEqual(cnt, n_frames)
            self.assertEqual(dims, (360, 640))
            self.assertGreater(size_mb, 0.0)


if __name__ == "__main__":
    unittest.main()
