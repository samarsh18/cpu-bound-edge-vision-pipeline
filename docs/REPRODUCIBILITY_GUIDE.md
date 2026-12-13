# Reproducibility Guide

## 1. Environment & Dependency Installation

Tested on Windows 11 (x86-64, AMD Ryzen 5 8645HS, `15.23 GB` RAM, Python `3.14.7`). Compatible with Python `3.10+`:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate | Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 2. Model Weights & Test Media Placement

Raw checkpoints (`.pt` / `.onnx`), benchmark MP4 files (`video1.mp4`–`video8.mp4`), and licensed COCO/VisDrone images are **intentionally excluded** from this lightweight repository. Place local model files and test videos at the following relative paths before running inference benchmarks:

```text
cpu-bound-edge-vision-pipeline/
├── models/
│   ├── yolo26n.pt                                      # Original COCO baseline checkpoint (provided locally via Ultralytics or base weights)
│   ├── yolo26n_phase5_1_best.pt                        # Fine-tuned Phase 5.1 PyTorch checkpoint
│   └── phase6_exports/
│       ├── yolo26n_phase5_1_fp32.onnx                  # Exported static [1,3,640,640] FP32 ONNX
│       └── yolo26n_phase5_1_int8_qop.onnx              # Preferred static INT8 QOperator ONNX (2.717 MiB)
├── dataset_phase4/
│   └── data.yaml                                       # Dataset YAML pointing to local COCO-2017 + VisDrone subsets
└── video/
    └── video1.mp4 ... video8.mp4                       # Local MP4 benchmark streams (or pass explicit paths via --videos)
```

- **Regenerating Fine-Tuned Weights (Requires GPU & Local `dataset_phase4`):**
  ```bash
  python scripts/train_yolo26n.py --config config/phase5_1_expB.yaml --train --save-best-as models/yolo26n_phase5_1_best.pt
  ```

## 3. Running Tests

```bash
# Run vision tracking, ONNX adapter, decoder, and async recording tests
python -m unittest discover -s tests -p "test_*.py" -v
```
*(Note: Unit tests for `TemporalTrackSmoother`, letterbox normalization, and `AsyncVideoRecorder` run standalone with zero external binaries; model/video integration tests automatically skip when local weights or sample videos are absent.)*

## 4. Running the CPU-Only Deployment Pipeline (Phase 7.1)

**Full 8-Video Core + Annotated Recording Benchmark (`CPUExecutionProvider` only):**
```bash
python scripts/deploy_phase7_1.py \
  --variant int8 \
  --mode both \
  --av-threads 3 \
  --ort-threads 4 \
  --cv-threads 2 \
  --torch-threads 4 \
  --out-dir output/phase7_1_optimized \
  --csv-out output/phase7_1_run.csv
```

**Single Video Recording Example (Custom Video Path):**
```bash
python scripts/deploy_phase7_1.py \
  --weights models/phase6_exports/yolo26n_phase5_1_int8_qop.onnx \
  --mode record \
  --videos /path/to/your_video.mp4 \
  --out-dir output/demo
```

**Evaluating Checkpoints on Local `dataset_phase4/` (CPU):**
```bash
python scripts/evaluate_detector.py --weights models/yolo26n.pt --coco-map --device cpu --imgsz 640
python scripts/evaluate_detector.py --weights models/yolo26n_phase5_1_best.pt --device cpu --imgsz 640
```
