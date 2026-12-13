# Demonstration Clips — CPU-Bound Edge Vision Pipeline

These three demonstration clips are unmodified continuous segments extracted directly from the final **Phase 7.1 CPU-only annotated outputs** (`output/phase7_1_optimized/*_phase7_1_int8.mp4`). Each clip preserves original playback speed, aspect ratio, bounding boxes, confidence percentages, `[R]`/`[P]` temporal tracker tags, ByteTrack IDs, and HUD telemetry without post-hoc detection filtering.

- **Deployed Model:** `models/phase6_exports/yolo26n_phase5_1_int8_qop.onnx` (`YOLO26n Phase 5.1`, static `INT8 QOperator U8S8`, `2.717 MiB`, `imgsz=640`)
- **Inference Runtime:** `ONNX Runtime 1.32.0` (`CPUExecutionProvider` only on `AMD Ryzen 5 8645HS`, zero GPU usage)
- **Tracking & Smoothing:** `ByteTrack` (`track_conf=0.10`, locked Phase 3.1 implementation) + `TemporalTrackSmoother` (velocity-adaptive EMA, confidence-weighted class hysteresis, `[0.10, 0.35)` verified-track recovery)
- **Encoding for Web Portability:** Transcoded from OpenCV `mp4v` (`output/phase7_1_optimized/`) to H.264 (`libx264`, `yuv420p`, `-movflags +faststart`) preserving exact source resolution, frame count, and FPS (`0` dropped or skipped frames).

---

## Clip Inventory & Technical Details

| Clip File | Demonstration Focus | Source Video (`Phase 7.1 Output`) | Exact Timestamps | Frames / FPS | Output Resolution | File Size | Detection Classes Shown |
|---|---|---|---|---:|---|---:|---|
| [`vehicle_detection_demo.mp4`](vehicle_detection_demo.mp4) | Highway multi-lane vehicle detection & tracking | `video5.mp4` (`video5_phase7_1_int8.mp4`) | `00:00:00` – `00:00:28` (`28.00 s`) | `672` / `24.00 FPS` | `640x360` (`16:9` preserved) | `7.16 MiB` (`7,509,525 B`) | `car`, `truck` |
| [`human_detection_demo.mp4`](human_detection_demo.mp4) | Elevated pedestrian crowd detection & long-horizon tracking | `video8.mp4` (`video8_phase7_1_int8.mp4`) | `00:00:00` – `00:00:20` (`20.00 s`) | `500` / `25.00 FPS` | `360x640` (`9:16` preserved) | `3.31 MiB` (`3,470,435 B`) | `person` (+ minor edge cart false-class near `15–20s`) |
| [`mixed_traffic_tracking_demo.mp4`](mixed_traffic_tracking_demo.mp4) | Elevated dense intersection CCTV with all 4 classes | `video4.mp4` (`video4_phase7_1_int8.mp4`) | `00:00:00` – `00:00:28` (`28.00 s`) | `840` / `30.00 FPS` | `360x640` (`9:16` preserved) | `6.95 MiB` (`7,289,395 B`) | `person`, `car`, `motorcycle`, `truck` |

**Total `demo_videos/` Video Payload:** `17.42 MiB` (`18,269,355` bytes) — lightweight and directly browser-playable.

---

## Selection Rationale

### 1. [`vehicle_detection_demo.mp4`](vehicle_detection_demo.mp4)
- **What it demonstrates:** Clean highway dashcam detection across passing lanes covering sedans, SUVs, pickup trucks (`TRUCK #2`), box trucks (`TRUCK #282`), and distant trailers, while maintaining stable persistent track IDs (`CAR #1`, `CAR #211`) across long travel spans.
- **Why selected:** Unlike `video3.mp4` (where the ego vehicle's hood reflects sky and triggers a persistent hood `CAR` box) or `video6.mp4` (where overhead tanker/trailer proportions occasionally flip `car`/`truck`), `video5.mp4` (`00:00–00:28`) produces clean highway vehicle separation with zero ego-vehicle false positives.

### 2. [`human_detection_demo.mp4`](human_detection_demo.mp4)
- **What it demonstrates:** Multi-person detection and continuous ID persistence (`PERSON #1`, `#3`, `#9`, `#13`, `#33`, `#8`) across varying distances as pedestrians traverse an elevated concourse over 20 seconds.
- **Why selected:** While `video7.mp4` (`50 fps`) has a very high crowd density, its total source duration is only `12.36 s` (`< 15 s`). `video8.mp4` (`00:00–00:20`) satisfies the `15–30 s` demonstration target while cleanly showcasing smooth pedestrian tracking from far entry to foreground exit. Near `15–20 s`, a passing vendor cart/stall near the top-right edge triggers an occasional `truck` box—left intact for transparent reporting.

### 3. [`mixed_traffic_tracking_demo.mp4`](mixed_traffic_tracking_demo.mp4)
- **What it demonstrates:** Simultaneous multi-class detection and ByteTrack identity persistence across **all four target classes** (`person`, `car`, `motorcycle`, `truck`) from an elevated urban intersection CCTV camera.
- **Why selected:** This `28 s` segment (`00:00–00:28` of `video4.mp4`) captures heavy multi-directional urban traffic with frequent turning motorcycles, riders (`person`), tightly spaced `car`s, and `truck`/van traffic (`#817`, `#322`), showcasing genuine multi-class tracking stability and `[R]` low-confidence occlusion recovery under complex scene density.
