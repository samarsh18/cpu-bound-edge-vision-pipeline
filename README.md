# CPU-Bound Edge Vision Pipeline

Real-time CPU-only multi-class road object detection (`person`, `car`, `motorcycle`, `truck`), ByteTrack multi-object tracking, velocity-adaptive temporal smoothing, and zero-drop asynchronous annotated MP4 recording built around fine-tuned, INT8-quantized `YOLO26n` on `ONNX Runtime CPUExecutionProvider`.

> **Student Details:** **Samar Sharma** | **Registration Number:** `25CBCE0568` | **Department:** CSE (Core Scope)  
> **Academic Submission & Scope Disclaimer:** This project is an academic engineering project submission (not published, peer-reviewed, or certified by IEEE). All CPU performance benchmarks were measured on **prerecorded MP4 videos** on an **x86-64 laptop CPU (`AMD Ryzen 5 8645HS`)**; no validation on embedded ARM boards or live hardware camera sensors is claimed.
>
> **Public GitHub Repository:** https://github.com/samarsh18/cpu-bound-edge-vision-pipeline
>
> **Project Documentation:**
> - **2-Page Project Overview:** [`docs/IEEE_Project_Overview.docx`](docs/IEEE_Project_Overview.docx)
> - **30-Page Comprehensive Technical Report:** [`docs/FINAL_COMPREHENSIVE_TECHNICAL_REPORT.docx`](docs/FINAL_COMPREHENSIVE_TECHNICAL_REPORT.docx)

---

## 1. Project Overview

Edge traffic monitoring and rider-assistance perception pipelines must maintain consistent accuracy and low latency (`>= 15.0 FPS`) across heterogeneous perspectives—two-wheeler POV dashcams, highway footage, foggy conditions, dense pedestrian crowds, and steep elevated CCTV—without relying on discrete GPU inference accelerators. This repository implements a complete CPU-bound vision stack that takes a pretrained `YOLO26n` detector from sub-15 FPS unoptimized execution (`13.12–14.86 FPS` on 4K inputs) to **`18.53–24.26 FPS` full annotated MP4 recording across all eight benchmark videos (`21.86 FPS` aggregate, `7,625 / 7,625` frames written, `0` dropped frames)** while shrinking deployment model footprint **3.46x** to **`2.717 MiB`**.

---

## 2. Problem Statement

Deploying standard pretrained `yolo26n.pt` + ByteTrack naively on CPU-only hardware fails across four dimensions:
1. **Perspective & Class Recall Deficit:** Pretrained COCO weights exhibit low recall (`0.5295` overall test recall) and struggle on elevated-view trucks (`0.4603` `mAP@0.50`).
2. **Fine-Tuning & Quantization Pitfalls:** Unfrozen `nc=80 -> 4` head replacement regresses precision (`Phase 5`), while Ultralytics' default `QDQ` INT8 export nearly halves CPU speed (`~14.0 FPS`) around FP32 SiLU activations.
3. **ByteTrack Starvation & Flicker:** High detection gating (`conf=0.35`) starves ByteTrack's low-confidence second-stage association pool (`[0.10, 0.35)`), producing `2,002` dropout gaps and `374` class flips across `7,625` frames.
4. **4K H.264 Decode & Recording Contention:** Synchronous OpenCV 4K decoding (`18–26 ms/f`), PyTorch NMS (`4–16 ms/f`), full-frame HUD blending, and ORT thread spin-locks saturate 100% CPU and pull 4K full recording below `15 FPS`.

---

## 3. Objectives

- Build a zero-leakage multi-perspective 4-class training/evaluation split (`person`, `car`, `motorcycle`, `truck`).
- Fine-tune `YOLO26n` carefully (`Phase 5.1`) to surpass pretrained `yolo26n.pt` across all four classes on held-out test imagery.
- Compress the model via static INT8 PTQ (`QOperator U8S8`) with `~3.46x` size reduction while beating original FP32 ONNX accuracy.
- Stabilize bounding boxes and track continuity via `TemporalTrackSmoother` + ByteTrack two-stage matching without changing `tracker.py` after Phase 3.1.
- Reach `>= 15.0 FPS` full annotated recording (`>= 16–18 FPS` preferred) on **every single benchmark video (`video1`–`video8`)** on CPU only with zero dropped frames.

---

## 4. Key Features

- **Hardware-Conscious INT8 Deployment:** Strict `ONNXRuntime CPUExecutionProvider` enforcement (`CUDAExecutionProvider` verified absent), preallocated float32 NCHW letterbox buffer (`0.55 ms`), and zero-copy transposed `torchvision.ops.nms` (`0.49 ms`).
- **Pipelined Bounded-Queue I/O:** Multi-threaded PyAV `AsyncVideoDecoder` (`Queue(8)`) + `CompactHUDRenderer` ROI banner (`0.29–0.94 ms`, copy-free) + `AsyncVideoRecorder` (`Queue(32)`) using blocking backpressure so **zero frames are silently dropped**.
- **Flicker-Resistant Tracking:** Velocity-adaptive EMA smoothing (`alpha in [0.32, 0.96]`), confidence-weighted class hysteresis (`1.25x` / `2` frames), `[0.10, 0.35)` low-confidence track recovery gated by prior high-confidence verification, `2`-frame holdover coasting, and `2%` border ghost suppression.
- **Strict Frame Accounting:** Automated post-write `cv2.VideoCapture` audit asserting `frames_decoded == frames_processed == frames_submitted == frames_written == verified_output_frames`.

---

## 5. System Architecture

![Complete System Architecture](architecture/fig01_system_architecture.png)

*See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) and [`architecture/fig02_end_to_end_pipeline.png`](architecture/fig02_end_to_end_pipeline.png) for detailed thread staging and pipeline modes (`Config A: Core`, `Config B: Decode+Core`, `Config C: Full Recording`).*

---

## 6. Technology Stack

| Layer | Technologies Used |
|---|---|
| **Detection & Tracking Base** | Python `3.14.7`, Ultralytics `8.4.151` (`YOLO26n`, `BYTETracker`), PyTorch `2.14.0`, TorchVision `ops.nms`, `lap>=0.5.12` |
| **CPU Runtime & Quantization** | `onnx==1.23.2`, `onnxruntime==1.32.0` (`CPUExecutionProvider`, `QuantFormat.QOperator U8S8`), `onnxslim==0.1.99` |
| **Streaming Video I/O** | `av==19.1.0` (`PyAV` / `libavcodec` H.264 + `libswscale`), `opencv-python==5.0.0`, `imageio-ffmpeg` |
| **Telemetry & Reporting** | `numpy==2.5.3`, `psutil==7.2.2`, `PyYAML`, `matplotlib`, `python-docx` |

---

## 7. Dataset Information

- **Curated Dataset (`dataset_phase4/`):** `1,359` verified ground-truth images containing **`11,030` bounding boxes** across four classes (`0: person`, `1: car`, `2: motorcycle`, `3: truck`):
  - **COCO 2017 Curated Traffic Subset:** `1,300` images (`1,000` `train2017` + `150` `val` + `150` `test`, disjoint `image_id`).
  - **VisDrone2019-DET-val Elevated Subset:** `59` unambiguous overhead images across `26` drone sequences partitioned at the **sequence level** (`39` train / `10` val / `10` test).
- **Split Totals:** `1,039` Train (`8,369` boxes) | `160` Validation (`1,298` boxes) | `160` Held-Out Test (`1,363` boxes).
- **Leakage Checks:** `0` shared source IDs/sequences and `0` duplicate image MD5 hashes across splits; held-out test was excluded from fine-tuning and INT8 calibration (`250` training images only).
- **Licensing Note:** COCO annotations are **CC BY 4.0** (source images governed by Flickr Terms of Use); VisDrone2019-DET is **CC BY-NC-SA 3.0**. Neither images nor annotations are redistributed in this repo.

---

## 8. Model Fine-Tuning Methodology

1. **Why Phase 5 Regressed:** Replacing `YOLO26n`'s 80-class head with a freshly initialized 4-class head and training all layers (`freeze=0`, `lr0=0.001`) on `1,039` images broke COCO background calibration (`390` test BG FPs; `0.5452` test `mAP@0.50` vs `0.5757` baseline).
2. **Phase 5.1 Recovery (`config/phase5_1_expB.yaml`):** Preserved all `708/708` pretrained weights (`nc=80` mapped to `{0,2,3,7}`), froze backbone modules `0..10` (`freeze=11`), trained only neck/head layers at `lr0=0.00015` (peaking Epoch 10, stopping cleanly via `EarlyStopping(patience=6)` at Epoch 16), then sliced the 12 output classification tensors (`cv3`/`one2one_cv3`) at indices `[0, 2, 3, 7]`:
   - **Held-Out PyTorch Test (`yolo26n_phase5_1_best.pt`):** Precision `0.7593`, Recall `0.5425`, **`mAP@0.50 = 0.6146` (`+0.0389` vs baseline)**, **`mAP@0.50-95 = 0.3988` (`+0.0208`)**.

---

## 9. FP32 vs INT8 Quantization

Exported to static `float32[1, 3, 640, 640]` ONNX (`opset=18`, `onnxslim`) and statically calibrated (`250` training-split images):

| Exported Model | Mode | Size (MiB) | Test Precision | Test Recall | Test `mAP@0.50` | Test `mAP@0.50-95` | Phase 6 4-Vid Dec+Core FPS |
|---|---|---:|---:|---:|---:|---:|---:|
| `yolo26n_orig_fp32.onnx` | FP32 ONNX | 9.470 | 0.7663 | 0.5218 | 0.5792 | 0.3816 | 24.05 FPS |
| `yolo26n_phase5_1_fp32.onnx` | **Preferred FP32** | 9.399 | 0.7472 | **0.5657** | **0.6235** | **0.4063** | **25.49 FPS** |
| `yolo26n_phase5_1_int8.onnx` | INT8 `QDQ` (`q=8`) | 2.793 | 0.7030 | 0.5341 | 0.5820 | 0.3479 | 13.89 FPS *(slow)* |
| **`yolo26n_phase5_1_int8_qop.onnx`** | **Preferred INT8 (`QOp`)** | **2.717 (`3.46x` smaller)** | **0.7615** | 0.5301 | **0.6040** | **0.3853** | 22.87 FPS |

- **Quantization Scope Note:** All `102 Conv` -> `QLinearConv` and `4 MatMul` -> `QLinearMatMul` weighted compute operators are INT8, while nonlinear ops (`Sigmoid`, `Mul`, `Add`, `Softmax`, `Resize`) and coordinate decoding remain FP32 to preserve accuracy. Note also that ONNX FP32 (`0.6235` `mAP50`) differs from PyTorch `.pt` (`0.6146`) because `.pt` runs the `one2one` end-to-end head whereas ONNX (`end2end=False`) decodes `[1, 8, 8400]` with explicit NMS.

![FP32 vs INT8 Test mAP Comparison](benchmarks/fig06_fp32_vs_int8_map.png)

---

## 10. ByteTrack and Temporal Smoothing

Unlocking `track_conf=0.10` in `src/vision/tracker.py` prevented `[0.10, 0.35)` detections from being discarded prior to `BYTETracker._split_detections()`, while `TemporalTrackSmoother` added adaptive EMA bounding-box smoothing (`[0.32..0.96]`), confidence-weighted class hysteresis, verified-track gating (`_verified_high_conf_ids`), `2`-frame holdover coasting, `2%` border suppression, and duplicate reconciliation—reducing size jitter **`-19.5%`**, acceleration jitter **`-20.0%`**, dropout gaps **`-39.9%`**, and class flips **`-42.0%`** across `7,625` frames (`tracker.py` held untouched through Phases 6–7.1).

---

## 11. Benchmark Results (Phase 7.1 CPU-Only)

Benchmarked on **AMD Ryzen 5 8645HS** (`CPUExecutionProvider`, prerecorded MP4s, `imgsz=640`, `av_threads=3`, `ort_threads=4`, `allow_spinning=False`):

| Video | Resolution | Frames (`Written / Drop`) | Before (Phase 7) Rec FPS | **After (Phase 7.1) Full Rec FPS** | Core / Dec+Core FPS | P95 Frame Latency | Target (`>=15 FPS`) |
|---|---|---|---:|---:|---:|---:|---|
| **Video 1** (`video1.mp4`) | `2160x3840` (4K) | `1,477 / 0` | 14.86 FPS | **23.54 FPS** (`+58.4%`) | 21.57 / 21.50 | 53.09 ms | **PASS** |
| **Video 2** (`video2.mp4`) | `1080x1920` | `1,499 / 0` | 18.34 FPS | **22.90 FPS** (`+24.9%`) | 25.79 / 25.72 | 52.60 ms | **PASS** |
| **Video 3** (`video3.mp4`) | `3840x2160` (4K) | `818 / 0` | 16.01 FPS | **21.25 FPS** (`+32.7%`) | 21.61 / 21.52 | 54.10 ms | **PASS** |
| **Video 4** (`video4.mp4`) | `1080x1920` | `1,076 / 0` | 16.07 FPS | **24.26 FPS** (`+51.0%`) | 22.05 / 21.95 | 52.57 ms | **PASS** |
| **Video 5** (`video5.mp4`) | `3840x2160` (4K) | `714 / 0` | 13.31 FPS | **20.63 FPS** (`+55.0%`) | 22.27 / 22.18 | 63.12 ms | **PASS** |
| **Video 6** (`video6.mp4`) | `2160x3840` (4K) | `907 / 0` | 14.14 FPS | **19.87 FPS** (`+40.5%`) | 23.10 / 22.93 | 63.43 ms | **PASS** |
| **Video 7** (`video7.mp4`) | `3840x2160` (4K) | `618 / 0` | 13.12 FPS | **18.53 FPS** (`+41.2%`) | 19.86 / 19.69 | 65.76 ms | **PASS** |
| **Video 8** (`video8.mp4`) | `1080x1920` | `516 / 0` | 18.95 FPS | **21.43 FPS** (`+13.1%`) | 22.51 / 22.41 | 58.20 ms | **PASS** |
| **Aggregate** | **8 Complete Videos** | **`7,625 / 0`** | **15.52 FPS** | **21.86 FPS (`+40.9%`)** | **22.52 / 22.42** | **45.7 ms avg** | **8 / 8 PASS** |

- **Unit and Integration Tests:** **64 / 64 passed** in full workspace validation (tracking smoothing, ONNX runtime shapes & providers, fast NMS parity, `AsyncVideoDecoder` backpressure, and MP4 output verification).

![Before vs After Optimization and 8-Video FPS](benchmarks/fig08_eight_video_fps.png)

### Sample Annotated Outputs
![Sample Camera Perspectives](sample_outputs/fig10_sample_camera_perspectives.png)

---

## Video Demonstrations

Continuous unmodified demonstration clips extracted from the final Phase 7.1 CPU-only outputs using our **`YOLO26n Phase 5.1 INT8 QOperator ONNX` (`yolo26n_phase5_1_int8_qop.onnx`, `2.717 MiB`)** detector paired with **`ByteTrack`** (`track_conf=0.10`) and **`TemporalTrackSmoother`** (velocity-adaptive EMA + confidence-weighted class hysteresis):

| Clip | Scene & Focus | Source (`Timestamps`) | Resolution / FPS | Size | Watch / Download |
|---|---|---|---:|---:|---|
| **1. Vehicle Detection** | Highway dashcam multi-lane `car` & `truck` tracking (`CAR #1`, `#211`, pickup & box trucks) | `video5.mp4` (`00:00–00:28`) | `640x360` @ `24.00 FPS` | `7.16 MiB` | [vehicle_detection_demo.mp4](https://github.com/samarsh18/cpu-bound-edge-vision-pipeline/blob/main/demo_videos/vehicle_detection_demo.mp4) ([Raw](https://raw.githubusercontent.com/samarsh18/cpu-bound-edge-vision-pipeline/main/demo_videos/vehicle_detection_demo.mp4)) |
| **2. Human Detection** | Elevated walkway multi-pedestrian `person` tracking across varying distances | `video8.mp4` (`00:00–00:20`) | `360x640` @ `25.00 FPS` | `3.31 MiB` | [human_detection_demo.mp4](https://github.com/samarsh18/cpu-bound-edge-vision-pipeline/blob/main/demo_videos/human_detection_demo.mp4) ([Raw](https://raw.githubusercontent.com/samarsh18/cpu-bound-edge-vision-pipeline/main/demo_videos/human_detection_demo.mp4)) |
| **3. Mixed Traffic & Tracking** | Elevated dense intersection CCTV tracking all 4 classes (`person`, `car`, `motorcycle`, `truck`) | `video4.mp4` (`00:00–00:28`) | `360x640` @ `30.00 FPS` | `6.95 MiB` | [mixed_traffic_tracking_demo.mp4](https://github.com/samarsh18/cpu-bound-edge-vision-pipeline/blob/main/demo_videos/mixed_traffic_tracking_demo.mp4) ([Raw](https://raw.githubusercontent.com/samarsh18/cpu-bound-edge-vision-pipeline/main/demo_videos/mixed_traffic_tracking_demo.mp4)) |

*Full clip metadata, timestamps, selection rationale, and known edge observations are documented in [`demo_videos/DEMO_README.md`](demo_videos/DEMO_README.md).*

1. **Vehicle Detection Demo (`demo_videos/vehicle_detection_demo.mp4`):** Showcases clean multi-lane highway detection of sedans, SUVs, pickup trucks, and box trucks with long-horizon tracking IDs (`CAR #1`, `CAR #211`) and no ego-vehicle hood false positives (`video5.mp4`, `00:00–00:28`, `672` frames).

2. **Human Detection Demo (`demo_videos/human_detection_demo.mp4`):** Demonstrates persistent multi-pedestrian localization and consistent ID assignment (`PERSON #1`, `#3`, `#9`, `#13`, `#33`) across near-to-far elevated distances without artificial frame filtering (`video8.mp4`, `00:00–00:20`, `500` frames).

3. **Mixed Traffic & Tracking Demo (`demo_videos/mixed_traffic_tracking_demo.mp4`):** Demonstrates dense elevated urban intersection tracking simultaneously handling `car`, `motorcycle`, `person` (riders), and `truck`/van targets with temporal smoothing and `[R]` low-confidence recovery tags (`video4.mp4`, `00:00–00:28`, `840` frames).

---

## 12. How to Install Dependencies & Run the Pipeline

1. **Install Dependencies:**
   ```bash
   python -m venv .venv
   # Activate virtual environment, then:
   pip install -r requirements.txt
   ```
2. **Place Models & Input Videos Locally:** Put your `.pt`/`.onnx` models under `models/` (`models/phase6_exports/yolo26n_phase5_1_int8_qop.onnx` for INT8 deployment) and `.mp4` streams under `video/` (see [`docs/REPRODUCIBILITY_GUIDE.md`](docs/REPRODUCIBILITY_GUIDE.md)).
3. **Run Unit Tests:**
   ```bash
   python -m unittest discover -s tests -p "test_*.py" -v
   ```
4. **Run CPU Deployment Pipeline (`Core` + `Full Recording`):**
   ```bash
   python scripts/deploy_phase7_1.py --variant int8 --mode both --av-threads 3 --ort-threads 4 --cv-threads 2 --torch-threads 4 --out-dir output/phase7_1_optimized
   ```

---

## 13. Project Directory Structure

```text
cpu-bound-edge-vision-pipeline/
├── README.md
├── requirements.txt
├── .gitignore
├── architecture/                   # System architecture & pipeline flowcharts (PNG)
├── benchmarks/                     # Consolidated Phase 1-7.1 CSV benchmark tables & charts
├── config/                         # Fine-tuning YAML hyperparameters (Phases 4 & 5.1)
├── demo_videos/                    # H.264 Phase 7.1 INT8 demonstration clips & DEMO_README.md
├── docs/                           # IEEE_Project_Overview.docx (2 pp.), FINAL_COMPREHENSIVE_TECHNICAL_REPORT.docx (30 pp.), architecture, summary, guide & references
├── sample_outputs/                 # Annotated output PNG frames & tracking comparisons
├── scripts/                        # Deployment, training, evaluation & dataset prep CLIs
├── src/
│   └── vision/                     # ONNX adapter, async decoder/recorder, ByteTrack + smoother, benchmark
└── tests/                          # Unit & integration test suite
```

---

## 14. Limitations

- **Prerecorded Laptop CPU Scope:** Tested exclusively on prerecorded MP4 streams on an x86-64 `Ryzen 5 8645HS` host (`15.23 GB` RAM); embedded ARM SBC hardware (Raspberry Pi / Jetson) and live camera ingest remain untested.
- **No Frame-Level Ground-Truth Track IDs on MP4s:** `dropout_gaps`, `short_tracks_lt5`, `id_switch_suspects`, and `duplicate_iou_pairs` serve as diagnostic stability proxies rather than formal `MOTA`/`IDF1`/`HOTA`.
- **Residual Detection Edge Cases:** Ego motorcycle handlebars/gloves (`video1`/`video2`) trigger occasional false positives without ROI masking, and distant `car <-> truck` boundary ambiguity remains in steep CCTV views.

---

## 15. References

See [`docs/REFERENCES.md`](docs/REFERENCES.md) for verified academic DOIs (Redmon et al. YOLO, Lin et al. COCO, Zhu et al. VisDrone, Zhang et al. ByteTrack, Jacob et al. INT8 Quantization, Nagel et al. Quantization White Paper), official Ultralytics/ONNX Runtime/PyAV documentation, and dataset licensing terms.
