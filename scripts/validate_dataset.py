"""
Phase 2 - Task 6: Dataset Quality & Leakage Validation Script

Verifies:
1. Every image in images/{train,val,test} has a corresponding label in labels/{train,val,test} (and vice versa).
2. All bounding-box coordinates are valid normalized floats in [0.0, 1.0] with w > 0, h > 0.
3. All class IDs are valid integers in {0, 1, 2, 3}.
4. Empty-label images are handled properly.
5. No duplicate images (by filename or MD5 hash) exist across splits.
6. No source video appears in multiple splits.
7. Reports class distribution per split.
"""

import csv
import hashlib
import logging
import sys
from collections import defaultdict
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("DatasetValidator")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset"
MANIFEST_CSV = DATASET_DIR / "splits_manifest.csv"
VALID_CLASSES = {0, 1, 2, 3}
CLASS_NAMES = {0: "person", 1: "car", 2: "motorcycle", 3: "truck"}


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def validate() -> bool:
    errors = []
    seen_hashes = {}
    seen_filenames = {}
    video_to_splits = defaultdict(set)
    class_counts = defaultdict(lambda: defaultdict(int))
    empty_images = defaultdict(int)
    image_counts = defaultdict(int)

    # Check manifest for source-video leakage
    if not MANIFEST_CSV.exists():
        logger.error(f"Missing manifest: {MANIFEST_CSV}")
        return False

    with open(MANIFEST_CSV, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            video_to_splits[row["source_video"]].add(row["split"])

    for vid, splits in video_to_splits.items():
        if len(splits) > 1:
            errors.append(f"LEAKAGE: Source video '{vid}' appears in multiple splits: {splits}")

    # Validate each split directory
    for split in ("train", "val", "test"):
        img_dir = DATASET_DIR / "images" / split
        lbl_dir = DATASET_DIR / "labels" / split

        imgs = sorted(img_dir.glob("*.jpg"))
        lbls = sorted(lbl_dir.glob("*.txt"))

        img_stems = {p.stem for p in imgs}
        lbl_stems = {p.stem for p in lbls}

        missing_lbls = img_stems - lbl_stems
        orphan_lbls = lbl_stems - img_stems
        if missing_lbls:
            errors.append(f"[{split}] Images missing labels: {sorted(missing_lbls)[:5]}")
        if orphan_lbls:
            errors.append(f"[{split}] Orphan labels without images: {sorted(orphan_lbls)[:5]}")

        for img_path in imgs:
            image_counts[split] += 1
            if img_path.name in seen_filenames:
                errors.append(f"Duplicate filename across splits: {img_path.name}")
            seen_filenames[img_path.name] = split

            digest = md5_file(img_path)
            if digest in seen_hashes:
                errors.append(f"Duplicate image content (MD5): {img_path.name} == {seen_hashes[digest]}")
            seen_hashes[digest] = f"{split}/{img_path.name}"

            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.exists():
                continue

            lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if not lines:
                empty_images[split] += 1
                continue

            for lnum, line in enumerate(lines, 1):
                parts = line.split()
                if len(parts) != 5:
                    errors.append(f"[{split}] {lbl_path.name}:{lnum} expected 5 columns, got {len(parts)}")
                    continue
                try:
                    cid = int(parts[0])
                    xc, yc, bw, bh = map(float, parts[1:])
                except ValueError:
                    errors.append(f"[{split}] {lbl_path.name}:{lnum} non-numeric values")
                    continue

                if cid not in VALID_CLASSES:
                    errors.append(f"[{split}] {lbl_path.name}:{lnum} invalid class ID {cid}")
                    continue

                if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
                    errors.append(f"[{split}] {lbl_path.name}:{lnum} invalid normalized bbox ({xc}, {yc}, {bw}, {bh})")
                    continue

                class_counts[split][CLASS_NAMES[cid]] += 1

    logger.info("=== DATASET VALIDATION SUMMARY ===")
    for split in ("train", "val", "test"):
        logger.info(
            f"  {split.upper():5s}: {image_counts[split]:3d} images ({empty_images[split]} empty) | "
            f"boxes={dict(class_counts[split])}"
        )
    logger.info(f"  Source videos per split: { {v: list(s)[0] for v, s in sorted(video_to_splits.items())} }")

    if errors:
        for e in errors:
            logger.error(e)
        return False

    logger.info("ALL QUALITY & LEAKAGE CHECKS PASSED.")
    return True


if __name__ == "__main__":
    ok = validate()
    sys.exit(0 if ok else 1)
