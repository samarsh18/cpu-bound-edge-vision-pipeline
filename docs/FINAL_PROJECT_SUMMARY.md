# Final Project Summary — CPU-Bound Edge Vision Pipeline

**Student Name:** Samar Sharma  
**Registration Number:** `25CBCE0568`  
**Department:** CSE (Core Scope)  
**Project:** CPU-Bound Edge Vision Pipeline (`Smart Rider`)  
**Status:** Academic Technical Project Submission *(Not published, peer-reviewed, or certified by IEEE)*  
**Evaluation Platform:** Prerecorded MP4 CPU-only benchmarks on AMD Ryzen 5 8645HS (`6` cores / `12` threads, `15.23 GB` RAM, `ONNX Runtime CPUExecutionProvider`)  
**Preferred INT8 Model:** `YOLO26n Phase 5.1 QOperator ONNX` (`yolo26n_phase5_1_int8_qop.onnx`, `2.717 MiB`)

---

## Key Verified Outcomes

- **Leakage-Free Dataset (`1,359` Images, `11,030` Boxes):** Curated `1,300` COCO 2017 traffic scenes + `59` sequence-split VisDrone2019-DET-val elevated images across `Train (1,039)`, `Val (160)`, and `Held-Out Test (160)` for `{person, car, motorcycle, truck}` with zero shared sources and zero MD5 duplicates across splits.
- **Controlled Fine-Tuning (`Phase 5 -> Phase 5.1`):** Overcame initial unfrozen `nc=4` regression (`0.5452` test `mAP50`) via `freeze=11` head-preserved training (`lr0=1.5e-4`), improving PyTorch held-out test results to **Precision `0.7593`, Recall `0.5425`, `mAP@0.50 = 0.6146`, `mAP@0.50-95 = 0.3988`**.
- **INT8 `QOperator` Compression:** Achieved **`3.46x` model-size reduction** (`9.399 MiB` FP32 ONNX -> `2.717 MiB` INT8 QOp ONNX) while retaining **`0.6040` test `mAP@0.50`** (`0.3853` `mAP50-95`), outperforming both default `QDQ` INT8 (`~14 FPS`, `-0.0584` `mAP50-95`) and the original FP32 ONNX model (`0.5792` test `mAP50`).
- **Flicker-Resistant Tracking (`Phase 3.1`):** Adaptive EMA + confidence hysteresis + `[0.10, 0.35)` ByteTrack second-stage association cut size jitter **`-19.5%`**, acceleration jitter **`-20.0%`**, dropout gaps **`-39.9%`**, and class flips **`-42.0%`** across `7,625` frames.
- **8-Video CPU Full Recording (`Phase 7.1`):** Pipelined PyAV decoding, preallocated letterbox preprocessing, `torchvision.ops.nms`, `allow_spinning=0`, and bounded async MP4 encoding lifted aggregate full recording throughput from **`15.52 FPS -> 21.86 FPS` (`+40.9%`)**, passing `>= 15.0 FPS` on **all 8/8 videos (`18.53–24.26 FPS`)** with **`7,625 / 7,625` verified frames (`0` dropped)** and **`64/64` tests passing** in the full evaluation workspace.

*(See [`benchmarks/PHASE7_1_CPU_BENCHMARK.csv`](../benchmarks/PHASE7_1_CPU_BENCHMARK.csv) and [`benchmarks/PHASE6_ACCURACY_COMPARISON.csv`](../benchmarks/PHASE6_ACCURACY_COMPARISON.csv) for exact per-video and per-variant measurements.)*
