# Architecture Overview — CPU-Bound Edge Vision Pipeline

## 1. Two-Stage Design: Offline Adaptation & Online Streaming CPU Runtime

![Complete System Architecture](../architecture/fig01_system_architecture.png)

The pipeline decouples heavy GPU/training concerns from lightweight CPU-only inference:

1. **Offline Adaptation (`scripts/train_yolo26n.py`, `config/phase5_1_expB.yaml`):**
   - Base architecture: `YOLO26n` (`24` modules: `Conv`/`C3k2`/`SPPF`/`C2PSA` backbone + PANet neck + dual `Detect` head).
   - Phase 5.1 Experiment B preserves all `708/708` pretrained parameters, freezes backbone layers `0..10` (`freeze=11`), fine-tunes neck/head layers `11..23` on `1,039` curated training images (`lr0=1.5e-4`, stopping cleanly at Epoch 16 with peak validation fitness at Epoch 10), and slices final classification channels `[0, 2, 3, 7]` into a compact 4-class model (`2,535,344` params).
   - Exported to static `[1, 3, 640, 640] -> [1, 8, 8400]` FP32 ONNX (`9.399 MiB`) and calibrated (`250` training images) into `QuantFormat.QOperator` (`U8S8` per-channel) INT8 ONNX (`2.717 MiB`, `102 QLinearConv + 4 QLinearMatMul`, with nonlinear `Sigmoid`/`Mul`/`Softmax` and decode nodes remaining FP32).

2. **Online CPU-Only Deployment (`scripts/deploy_phase7_1.py`):**

![End-to-End Threaded Execution Flowchart](../architecture/fig02_end_to_end_pipeline.png)

   - **`AsyncVideoDecoder` (`src/vision/recorder.py`):** Multi-threaded PyAV (`av==19.1.0`, `thread_type="AUTO"`, `av_threads=3`) H.264 decoder with direct `libswscale` 640-edge downscaling into a FIFO `queue.Queue(maxsize=8)` with blocking backpressure (fallback to `cv2.VideoCapture`).
   - **`ONNXRuntimeDetector` (`src/vision/onnx_adapter.py`):** Enforces `CPUExecutionProvider` exclusively (`allow_spinning=False`, `intra_op_threads=4`), uses a preallocated `(1, 3, 640, 640)` float32 NCHW letterbox buffer, finite-output check, NumPy pre-filtering + `torchvision.ops.nms`, and `scale_boxes`.
   - **Unchanged Phase 3.1 `ObjectTracker` & `TemporalTrackSmoother` (`src/vision/tracker.py`):** Feeds `track_conf=0.10` so `BYTETracker` receives both high (`>= 0.25`) and low-confidence (`[0.10, 0.35)`) pools, paired with velocity-adaptive EMA smoothing (`[0.32..0.96]`), confidence-weighted class hysteresis (`1.25x` margin, `2` frames), `2`-frame holdover coasting, `2%` edge exit guard, and duplicate track reconciliation.
   - **`CompactHUDRenderer` & `AsyncVideoRecorder` (`src/vision/recorder.py`):** Blends only a `54 px` ROI top telemetry banner (`copy_frame=False` on freshly decoded frames) and writes `mp4v` MP4 streams asynchronously via `queue.Queue(maxsize=32)` with blocking backpressure and post-write `cv2.VideoCapture` frame-count verification.
