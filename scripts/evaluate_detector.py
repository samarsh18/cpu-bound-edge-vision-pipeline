"""
Phase 4 & 5 Consistent Detector Evaluation Script

Evaluates either the pretrained 80-class `models/yolo26n.pt` (via COCO->4-class
mapping {0:0, 2:1, 3:2, 7:3}) OR a fine-tuned 4-class checkpoint (identity mapping
{0:0, 1:1, 2:2, 3:3}) on `dataset_phase4/` `val` and `test` splits.

Measures:
- Precision, Recall, mAP50, mAP50-95 (overall and per-class)
- CPU inference latency & FPS (`device='cpu'`, `imgsz=640`)
"""

import argparse
import csv
import logging
import time
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.utils.metrics import DetMetrics, box_iou

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("Phase4Evaluator")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset_phase4"
CUSTOM_NAMES = {0: "person", 1: "car", 2: "motorcycle", 3: "truck"}
COCO_TO_CUSTOM = {0: 0, 2: 1, 3: 2, 7: 3}
IDENTITY_MAP = {0: 0, 1: 1, 2: 2, 3: 3}


def match_predictions(pred_classes: torch.Tensor, true_classes: torch.Tensor, iou: torch.Tensor, iouv: torch.Tensor) -> torch.Tensor:
    correct = np.zeros((pred_classes.shape[0], iouv.shape[0]), dtype=bool)
    correct_class = true_classes[:, None] == pred_classes
    iou_np = (iou * correct_class).cpu().numpy()
    for i, threshold in enumerate(iouv.cpu().tolist()):
        matches = np.nonzero(iou_np >= threshold)
        matches = np.array(matches).T
        if matches.shape[0]:
            if matches.shape[0] > 1:
                matches = matches[iou_np[matches[:, 0], matches[:, 1]].argsort()[::-1]]
                matches = matches[np.unique(matches[:, 1], return_index=True)[1]]
                matches = matches[np.unique(matches[:, 0], return_index=True)[1]]
            correct[matches[:, 1].astype(int), i] = True
    return torch.from_numpy(correct)


def load_gt_boxes(label_path: Path, img_w: int, img_h: int) -> torch.Tensor:
    """Returns tensor shape (M, 5): [cls_id, x1, y1, x2, y2] in pixel coordinates."""
    if not label_path.exists():
        return torch.zeros((0, 5), dtype=torch.float32)
    rows = []
    for ln in label_path.read_text(encoding="utf-8").splitlines():
        parts = ln.strip().split()
        if len(parts) == 5:
            cid = int(parts[0])
            xc, yc, bw, bh = map(float, parts[1:])
            x1 = (xc - bw / 2.0) * img_w
            y1 = (yc - bh / 2.0) * img_h
            x2 = (xc + bw / 2.0) * img_w
            y2 = (yc + bh / 2.0) * img_h
            rows.append([float(cid), x1, y1, x2, y2])
    if not rows:
        return torch.zeros((0, 5), dtype=torch.float32)
    return torch.tensor(rows, dtype=torch.float32)


def evaluate_split(
    model: YOLO,
    split: str,
    class_map: Dict[int, int],
    imgsz: int = 640,
    device: str = "cpu",
) -> List[Dict]:
    img_dir = DATASET_DIR / "images" / split
    lbl_dir = DATASET_DIR / "labels" / split
    imgs = sorted(img_dir.glob("*.jpg"))

    metrics = DetMetrics(names=CUSTOM_NAMES)
    iouv = torch.linspace(0.5, 0.95, 10)
    filter_classes = list(class_map.keys())

    # Warmup 3 dummy frames on target device
    dummy = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
    for _ in range(3):
        model.predict(source=dummy, device=device, imgsz=imgsz, conf=0.001, classes=filter_classes, verbose=False)

    latencies_ms = []
    for img_path in imgs:
        im = cv2.imread(str(img_path))
        if im is None:
            continue
        ih, iw = im.shape[:2]
        gt = load_gt_boxes(lbl_dir / f"{img_path.stem}.txt", iw, ih)

        t0 = time.perf_counter()
        res = model.predict(
            source=im,
            device=device,
            imgsz=imgsz,
            conf=0.001,
            iou=0.70,
            max_det=300,
            classes=filter_classes,
            verbose=False,
        )[0]
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        boxes = res.boxes
        pred_xyxy = []
        pred_conf = []
        pred_cls = []
        if boxes is not None and len(boxes) > 0:
            for b in boxes:
                raw_c = int(b.cls[0].item())
                if raw_c in class_map:
                    pred_xyxy.append(b.xyxy[0].cpu())
                    pred_conf.append(float(b.conf[0].item()))
                    pred_cls.append(class_map[raw_c])

        if pred_xyxy:
            p_boxes = torch.stack(pred_xyxy).float()
            p_confs = torch.tensor(pred_conf, dtype=torch.float32)
            p_clss = torch.tensor(pred_cls, dtype=torch.float32)
        else:
            p_boxes = torch.zeros((0, 4), dtype=torch.float32)
            p_confs = torch.zeros((0,), dtype=torch.float32)
            p_clss = torch.zeros((0,), dtype=torch.float32)

        t_clss = gt[:, 0] if len(gt) else torch.zeros((0,), dtype=torch.float32)
        t_boxes = gt[:, 1:] if len(gt) else torch.zeros((0, 4), dtype=torch.float32)

        if len(p_boxes) and len(t_boxes):
            iou_mat = box_iou(t_boxes, p_boxes)
            correct = match_predictions(p_clss, t_clss, iou_mat, iouv)
        else:
            correct = torch.zeros((len(p_boxes), len(iouv)), dtype=torch.bool)

        metrics.update_stats({
            "tp": correct.cpu().numpy(),
            "conf": p_confs.cpu().numpy(),
            "pred_cls": p_clss.cpu().numpy(),
            "target_cls": t_clss.cpu().numpy(),
            "target_img": np.unique(t_clss.cpu().numpy()),
            "im_name": img_path.name,
        })

    metrics.process()
    avg_ms = sum(latencies_ms) / len(latencies_ms) if latencies_ms else 0.0
    fps = 1000.0 / avg_ms if avg_ms > 0 else 0.0

    # Also measure operating-point CPU speed at conf=0.35 on 100 frames
    op_latencies = []
    for img_path in imgs[:100]:
        im = cv2.imread(str(img_path))
        if im is None:
            continue
        t0 = time.perf_counter()
        _ = model.predict(source=im, device=device, imgsz=imgsz, conf=0.35, classes=filter_classes, verbose=False)
        op_latencies.append((time.perf_counter() - t0) * 1000.0)
    op_ms = sum(op_latencies) / len(op_latencies) if op_latencies else 0.0
    op_fps = 1000.0 / op_ms if op_ms > 0 else 0.0

    rows = [{
        "model": Path(model.ckpt_path).name if getattr(model, "ckpt_path", None) else "yolo",
        "split": split,
        "images": len(imgs),
        "class_name": "ALL",
        "instances": int(metrics.nt_per_class.sum()),
        "precision": round(float(metrics.box.mp), 4),
        "recall": round(float(metrics.box.mr), 4),
        "map50": round(float(metrics.box.map50), 4),
        "map50_95": round(float(metrics.box.map), 4),
        "cpu_eval_ms": round(avg_ms, 2),
        "cpu_eval_fps": round(fps, 2),
        "cpu_op035_ms": round(op_ms, 2),
        "cpu_op035_fps": round(op_fps, 2),
    }]

    for idx, cname in CUSTOM_NAMES.items():
        p_c, r_c, ap50_c, ap_c = metrics.box.class_result(idx)
        rows.append({
            "model": rows[0]["model"],
            "split": split,
            "images": len(imgs),
            "class_name": cname,
            "instances": int(metrics.nt_per_class[idx]),
            "precision": round(float(p_c), 4),
            "recall": round(float(r_c), 4),
            "map50": round(float(ap50_c), 4),
            "map50_95": round(float(ap_c), 4),
            "cpu_eval_ms": round(avg_ms, 2),
            "cpu_eval_fps": round(fps, 2),
            "cpu_op035_ms": round(op_ms, 2),
            "cpu_op035_fps": round(op_fps, 2),
        })

    logger.info(
        f"[{split.upper()}] ALL: P={rows[0]['precision']:.4f} R={rows[0]['recall']:.4f} "
        f"mAP50={rows[0]['map50']:.4f} mAP50-95={rows[0]['map50_95']:.4f} | "
        f"CPU(conf=0.35)={op_ms:.2f}ms ({op_fps:.2f} FPS)"
    )
    return rows


def main():
    parser = argparse.ArgumentParser(description="Evaluate YOLO detector on dataset_phase4/")
    parser.add_argument("--weights", type=str, default=str(PROJECT_ROOT / "models" / "yolo26n.pt"))
    parser.add_argument("--coco-map", action="store_true", help="Map COCO IDs {0,2,3,7}->{0,1,2,3} (for pretrained weights)")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--out-csv", type=str, default=str(PROJECT_ROOT / "reports" / "PHASE4_BASELINE_METRICS.csv"))
    args = parser.parse_args()

    model = YOLO(args.weights)
    cmap = COCO_TO_CUSTOM if args.coco_map else IDENTITY_MAP

    all_rows = []
    for sp in ("val", "test"):
        all_rows.extend(evaluate_split(model, sp, cmap, imgsz=args.imgsz, device=args.device))

    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)
    logger.info(f"Saved evaluation metrics to {out_path}")


if __name__ == "__main__":
    main()
