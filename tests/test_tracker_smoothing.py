"""
Unit tests for Phase 3 & Phase 3.1 TemporalTrackSmoother and ObjectTracker behavior.
Runs completely headless without video files or GPU hardware.
"""

import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vision.tracker import ObjectTracker, TemporalTrackSmoother, TrackedObject


def make_track(
    track_id: int = 1,
    class_id: int = 2,
    class_name: str = "car",
    confidence: float = 0.80,
    bbox=(200, 200, 300, 300),
    frame_index: int = 1,
    track_age: int = 1,
    history=None,
) -> TrackedObject:
    cx = (bbox[0] + bbox[2]) / 2.0
    cy = (bbox[1] + bbox[3]) / 2.0
    return TrackedObject(
        track_id=track_id,
        class_id=class_id,
        class_name=class_name,
        confidence=confidence,
        bbox=bbox,
        center_x=cx,
        center_y=cy,
        frame_index=frame_index,
        timestamp=frame_index / 25.0,
        track_age=track_age,
        last_seen=frame_index,
        history=history if history is not None else [(cx, cy)],
    )


def make_mock_box(track_id: int, cls_id: int, conf: float, xyxy):
    box = MagicMock()
    box.id = torch.tensor([float(track_id)])
    box.cls = torch.tensor([float(cls_id)])
    box.conf = torch.tensor([float(conf)])
    box.xyxy = torch.tensor([list(xyxy)], dtype=torch.float32)
    return box


class TestTemporalTrackSmoother(unittest.TestCase):
    def test_fixed_ema_coordinate_and_confidence_smoothing(self):
        smoother = TemporalTrackSmoother(smooth_alpha=0.5, holdover_frames=2, adaptive_smoothing=False)
        t1 = make_track(bbox=(100, 100, 200, 200), confidence=0.80, frame_index=1, track_age=1)
        out1 = smoother.update([t1], frame_index=1, timestamp=0.04, frame_shape=(720, 1280))
        self.assertEqual(out1[0].bbox, (100, 100, 200, 200))
        self.assertAlmostEqual(out1[0].confidence, 0.80, places=4)
        self.assertFalse(out1[0].is_coasted)

        t2 = make_track(bbox=(120, 100, 220, 200), confidence=0.60, frame_index=2, track_age=2)
        out2 = smoother.update([t2], frame_index=2, timestamp=0.08, frame_shape=(720, 1280))
        self.assertEqual(out2[0].bbox, (110, 100, 210, 200))
        self.assertAlmostEqual(out2[0].confidence, 0.70, places=4)

    def test_adaptive_smoothing_high_speed_vs_slow(self):
        smoother = TemporalTrackSmoother(smooth_alpha=0.45, adaptive_smoothing=True, alpha_min=0.32, alpha_max=0.85)
        shape = (720, 1280)
        # Slow object (2px move on 141px diag -> ~1.4% disp) uses low alpha ~0.32
        smoother.update([make_track(track_id=1, bbox=(100, 100, 200, 200), frame_index=1)], 1, 0.04, shape)
        slow_out = smoother.update([make_track(track_id=1, bbox=(102, 100, 202, 200), frame_index=2, track_age=2)], 2, 0.08, shape)
        # 100 + 0.32*2 = 100.64 -> 101
        self.assertLessEqual(abs(slow_out[0].bbox[0] - 101), 1)

        # Fast object (40px jump on 141px diag -> ~28% disp) uses high alpha ~0.85 (minimal lag!)
        smoother.update([make_track(track_id=2, bbox=(100, 300, 200, 400), frame_index=1)], 1, 0.04, shape)
        fast_out = smoother.update([make_track(track_id=2, bbox=(140, 300, 240, 400), frame_index=2, track_age=2)], 2, 0.08, shape)
        # 100 + 0.85*40 = 134 (vs 118 with fixed alpha=0.45!)
        self.assertGreaterEqual(fast_out[0].bbox[0], 130)

    def test_class_stability_hysteresis_and_genuine_correction(self):
        smoother = TemporalTrackSmoother(
            smooth_alpha=0.45, holdover_frames=2, class_hysteresis_margin=1.25, class_switch_streak=2
        )
        for f in range(1, 4):
            smoother.update(
                [make_track(class_id=2, class_name="car", confidence=0.75, frame_index=f, track_age=f)],
                frame_index=f,
                timestamp=f * 0.04,
            )
        # Single-frame flip to truck must stay 'car'
        out4 = smoother.update(
            [make_track(class_id=7, class_name="truck", confidence=0.55, frame_index=4, track_age=4)],
            frame_index=4,
            timestamp=0.16,
        )
        self.assertEqual(out4[0].class_name, "car")
        self.assertGreaterEqual(smoother.class_switches_suppressed, 1)

        # Sustained high-confidence evidence for 'truck' eventually allows genuine correction (not permanently locked)
        switched = False
        for f in range(5, 10):
            out = smoother.update(
                [make_track(class_id=7, class_name="truck", confidence=0.92, frame_index=f, track_age=f)],
                frame_index=f,
                timestamp=f * 0.04,
            )
            if out[0].class_name == "truck":
                switched = True
        self.assertTrue(switched)

    def test_holdover_dropout_recovery_and_genuine_redetection(self):
        smoother = TemporalTrackSmoother(smooth_alpha=0.45, holdover_frames=2, min_confirm_age=3)
        shape = (720, 1280)
        for f in range(1, 4):
            smoother.update(
                [make_track(bbox=(300 + f * 2, 300, 400 + f * 2, 400), frame_index=f, track_age=f)],
                frame_index=f,
                timestamp=f * 0.04,
                frame_shape=shape,
            )

        out4 = smoother.update([], frame_index=4, timestamp=0.16, frame_shape=shape)
        self.assertEqual(len(out4), 1)
        self.assertTrue(out4[0].is_coasted)

        out5 = smoother.update(
            [make_track(bbox=(312, 300, 412, 400), frame_index=5, track_age=4)],
            frame_index=5,
            timestamp=0.20,
            frame_shape=shape,
        )
        self.assertEqual(len(out5), 1)
        self.assertFalse(out5[0].is_coasted)
        self.assertEqual(smoother.dropouts_recovered, 1)
        self.assertEqual(smoother.coasted_recovered_boxes, 1)
        self.assertEqual(smoother.coasted_stale_ghost_boxes, 0)

    def test_stale_ghost_expiration_and_min_confirm_age(self):
        smoother = TemporalTrackSmoother(smooth_alpha=0.45, holdover_frames=2, min_confirm_age=3)
        shape = (720, 1280)

        smoother.update([make_track(track_id=10, frame_index=1, track_age=1)], 1, 0.04, shape)
        smoother.update([make_track(track_id=10, frame_index=2, track_age=2)], 2, 0.08, shape)
        self.assertEqual(smoother.update([], 3, 0.12, shape), [])
        self.assertEqual(smoother.coasted_emissions, 0)

        for f in range(1, 4):
            smoother.update([make_track(track_id=20, frame_index=f, track_age=f)], f, f * 0.04, shape)
        self.assertEqual(len(smoother.update([], 4, 0.16, shape)), 1)
        self.assertEqual(len(smoother.update([], 5, 0.20, shape)), 1)
        self.assertEqual(len(smoother.update([], 6, 0.24, shape)), 0)
        self.assertEqual(smoother.coasted_emissions, 2)
        self.assertEqual(smoother.coasted_stale_ghost_boxes, 2)

    def test_edge_exit_guard_suppresses_ghosts(self):
        smoother = TemporalTrackSmoother(smooth_alpha=0.45, holdover_frames=2, min_confirm_age=3, edge_exit_margin=0.02)
        shape = (720, 1280)
        for f in range(1, 4):
            smoother.update([make_track(track_id=5, bbox=(1180, 300, 1275, 420), frame_index=f, track_age=f)], f, f * 0.04, shape)
        out4 = smoother.update([], 4, 0.16, shape)
        self.assertEqual(out4, [])
        self.assertEqual(smoother.edge_exit_suppressed, 1)
        self.assertEqual(smoother.coasted_emissions, 0)

    def test_duplicate_track_reconciliation(self):
        smoother = TemporalTrackSmoother(smooth_alpha=0.45, holdover_frames=2, min_confirm_age=3, duplicate_iou_thresh=0.72)
        shape = (720, 1280)

        # 1. Coasted ID=1 overlapping newly spawned real ID=2 (same object) -> coasted ID=1 must be suppressed
        for f in range(1, 4):
            smoother.update([make_track(track_id=1, bbox=(300, 300, 420, 420), frame_index=f, track_age=f)], f, f * 0.04, shape)
        out4 = smoother.update([make_track(track_id=2, bbox=(305, 305, 425, 425), frame_index=4, track_age=1)], 4, 0.16, shape)
        self.assertEqual([o.track_id for o in out4], [2])
        self.assertEqual(smoother.duplicate_coasted_suppressed, 1)

        # 2. Cross-class double-box on same physical vehicle (IoU >= 0.72, car + truck) -> suppress lower-age/conf duplicate
        out5 = smoother.update([
            make_track(track_id=10, class_id=2, class_name="car", confidence=0.82, bbox=(500, 300, 620, 420), frame_index=5, track_age=4),
            make_track(track_id=11, class_id=7, class_name="truck", confidence=0.41, bbox=(504, 302, 622, 422), frame_index=5, track_age=1),
        ], 5, 0.20, shape)
        self.assertEqual([o.track_id for o in out5], [10])
        self.assertEqual(smoother.duplicate_observed_suppressed, 1)

        # 3. Two distinct overlapping vehicles (IoU ~ 0.30 < 0.72) -> both must be preserved!
        out6 = smoother.update([
            make_track(track_id=20, class_id=2, class_name="car", confidence=0.85, bbox=(100, 300, 220, 420), frame_index=6, track_age=3),
            make_track(track_id=21, class_id=2, class_name="car", confidence=0.80, bbox=(175, 300, 295, 420), frame_index=6, track_age=3),
        ], 6, 0.24, shape)
        self.assertEqual(sorted(o.track_id for o in out6 if not o.is_coasted), [20, 21])

    def test_reset_clears_metrics_and_state(self):
        smoother = TemporalTrackSmoother(smooth_alpha=0.45, holdover_frames=2, min_confirm_age=3)
        for f in range(1, 4):
            smoother.update([make_track(frame_index=f, track_age=f)], f, f * 0.04, (720, 1280))
        smoother.update([], 4, 0.16, (720, 1280))
        self.assertEqual(smoother.coasted_emissions, 1)
        smoother.reset()
        self.assertEqual(smoother.coasted_emissions, 0)
        self.assertEqual(smoother.update([], 5, 0.20, (720, 1280)), [])


class TestObjectTrackerIntegration(unittest.TestCase):
    def test_legacy_mode_disables_smoother_and_low_conf(self):
        mock_detector = MagicMock()
        mock_detector.device = "cpu"
        mock_detector.default_imgsz = 640
        tracker = ObjectTracker(detector=mock_detector)
        self.assertIsNone(tracker.smoother)
        self.assertFalse(tracker.low_conf_recovery)
        stats = tracker.get_track_statistics()
        self.assertNotIn("coasted_emissions", stats)

    def test_low_conf_recovery_gates_unverified_and_recovers_verified(self):
        mock_detector = MagicMock()
        mock_detector.device = "cpu"
        mock_detector.default_imgsz = 640
        mock_detector.conf_threshold = 0.35
        mock_detector.target_classes = {2: "car"}

        tracker = ObjectTracker(
            detector=mock_detector,
            smooth_alpha=0.45,
            holdover_frames=2,
            low_conf_recovery=True,
            track_conf=0.10,
        )
        dummy = np.zeros((360, 640, 3), dtype=np.uint8)

        # Frame 1: Track 1 verified at 0.70; Track 99 unverified at 0.18 -> Track 99 filtered!
        res1 = MagicMock()
        res1.boxes = [make_mock_box(1, 2, 0.70, (100, 100, 200, 200)), make_mock_box(99, 2, 0.18, (400, 100, 480, 180))]
        mock_detector.model.track.return_value = [res1]
        out1 = tracker.track(dummy, frame_index=1, timestamp=0.04, imgsz=640)
        # Verify conf=0.10 was passed to model.track
        self.assertAlmostEqual(mock_detector.model.track.call_args.kwargs["conf"], 0.10)
        self.assertEqual([o.track_id for o in out1], [1])
        self.assertEqual(tracker.low_conf_unverified_filtered, 1)

        # Frame 2: Track 1 dips to 0.21 (recovered by ByteTrack stage-2!) -> Track 1 emitted with is_low_conf_recovered=True
        res2 = MagicMock()
        res2.boxes = [make_mock_box(1, 2, 0.21, (105, 100, 205, 200))]
        mock_detector.model.track.return_value = [res2]
        out2 = tracker.track(dummy, frame_index=2, timestamp=0.08, imgsz=640)
        self.assertEqual([o.track_id for o in out2], [1])
        self.assertTrue(out2[0].is_low_conf_recovered)
        self.assertEqual(tracker.low_conf_recovered_obs, 1)


if __name__ == "__main__":
    unittest.main()
