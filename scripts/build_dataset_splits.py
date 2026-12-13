"""
Phase 2 - Tasks 4 & 5: Leakage-Free Split Manifest & Dataset Builder

Creates `dataset/splits_manifest.csv` and `reports/PHASE2_SPLIT_MANIFEST.csv`
before copying images and preliminary pseudo-labels into:
  dataset/images/{train,val,test}/
  dataset/labels/{train,val,test}/
Also generates `dataset/data.yaml` and `reports/PHASE2_CLASS_DISTRIBUTION.csv`.
"""

import csv
import logging
import shutil
from collections import defaultdict
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("SplitBuilder")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset"
RAW_FRAMES_DIR = DATASET_DIR / "raw_frames"
AUTO_ANN_DIR = DATASET_DIR / "auto_annotations"
METADATA_CSV = DATASET_DIR / "raw_frames_metadata.csv"
REPORTS_DIR = PROJECT_ROOT / "reports"

# Strict source-video-level split (every split contains all 4 primary classes)
VIDEO_SPLIT_MAP = {
    "video1.mp4": "train",
    "video3.mp4": "train",
    "video6.mp4": "train",
    "video7.mp4": "train",
    "video4.mp4": "val",
    "video8.mp4": "val",
    "video2.mp4": "test",
    "video5.mp4": "test",
}

CLASS_NAMES = {0: "person", 1: "car", 2: "motorcycle", 3: "truck"}


def build_splits() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    with open(METADATA_CSV, "r", encoding="utf-8") as f:
        metadata_rows = list(csv.DictReader(f))

    manifest_rows = []
    for row in metadata_rows:
        src_video = row["source_video"]
        split = VIDEO_SPLIT_MAP[src_video]
        img_name = row["image_filename"]
        lbl_name = f"{Path(img_name).stem}.txt"
        manifest_rows.append({
            "image_filename": img_name,
            "label_filename": lbl_name,
            "source_video": src_video,
            "frame_index": row["frame_index"],
            "timestamp_s": row["timestamp_s"],
            "split": split,
            "annotation_status": "preliminary_pseudo_label",
        })

    # Write split manifests BEFORE copying files
    for manifest_path in [DATASET_DIR / "splits_manifest.csv", REPORTS_DIR / "PHASE2_SPLIT_MANIFEST.csv"]:
        with open(manifest_path, "w", newline="", encoding="utf-8") as f:
            fieldnames = [
                "image_filename",
                "label_filename",
                "source_video",
                "frame_index",
                "timestamp_s",
                "split",
                "annotation_status",
            ]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(manifest_rows)
        logger.info(f"Wrote manifest: {manifest_path}")

    # Create split directories and copy files
    for split in ("train", "val", "test"):
        (DATASET_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (DATASET_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

    split_class_counts = defaultdict(lambda: defaultdict(int))
    split_image_counts = defaultdict(int)

    for mrow in manifest_rows:
        split = mrow["split"]
        img_name = mrow["image_filename"]
        lbl_name = mrow["label_filename"]

        src_img = RAW_FRAMES_DIR / img_name
        src_lbl = AUTO_ANN_DIR / lbl_name
        dst_img = DATASET_DIR / "images" / split / img_name
        dst_lbl = DATASET_DIR / "labels" / split / lbl_name

        shutil.copy2(src_img, dst_img)
        shutil.copy2(src_lbl, dst_lbl)
        split_image_counts[split] += 1

        with open(dst_lbl, "r", encoding="utf-8") as lf:
            for line in lf:
                parts = line.strip().split()
                if parts:
                    cid = int(parts[0])
                    split_class_counts[split][CLASS_NAMES[cid]] += 1

    # Write class distribution CSV
    dist_csv = REPORTS_DIR / "PHASE2_CLASS_DISTRIBUTION.csv"
    with open(dist_csv, "w", newline="", encoding="utf-8") as f:
        fieldnames = ["split", "images", "person", "car", "motorcycle", "truck", "total_boxes", "status"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        totals = defaultdict(int)
        total_imgs = 0
        for split in ("train", "val", "test"):
            c = split_class_counts[split]
            t_boxes = sum(c.values())
            total_imgs += split_image_counts[split]
            for k in CLASS_NAMES.values():
                totals[k] += c[k]
            writer.writerow({
                "split": split,
                "images": split_image_counts[split],
                "person": c["person"],
                "car": c["car"],
                "motorcycle": c["motorcycle"],
                "truck": c["truck"],
                "total_boxes": t_boxes,
                "status": "preliminary_pseudo_labels",
            })
        writer.writerow({
            "split": "total",
            "images": total_imgs,
            "person": totals["person"],
            "car": totals["car"],
            "motorcycle": totals["motorcycle"],
            "truck": totals["truck"],
            "total_boxes": sum(totals.values()),
            "status": "preliminary_pseudo_labels",
        })
    logger.info(f"Wrote class distribution: {dist_csv}")

    # Write dataset/data.yaml
    data_yaml = DATASET_DIR / "data.yaml"
    yaml_content = f"""# Smart Rider CPU-Bound Edge Vision Pipeline - Dataset Configuration
# NOTE: Labels currently contain preliminary YOLO26n pseudo-labels.
# Complete manual verification/correction of dataset/manual_review_queue.csv
# is recommended before final fine-tuning.
#
# Custom ID -> Original COCO ID mapping:
#   0: person     (COCO 0)
#   1: car        (COCO 2)
#   2: motorcycle (COCO 3)
#   3: truck      (COCO 7)
# Excluded due to insufficient positive examples: bicycle (COCO 1), bus (COCO 5)

path: {DATASET_DIR.as_posix()}
train: images/train
val: images/val
test: images/test

nc: 4
names:
  0: person
  1: car
  2: motorcycle
  3: truck
"""
    data_yaml.write_text(yaml_content, encoding="utf-8")
    logger.info(f"Wrote {data_yaml}")


if __name__ == "__main__":
    build_splits()
