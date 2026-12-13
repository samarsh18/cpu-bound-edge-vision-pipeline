"""
Phase 5.1 - Leakage-Free Expanded Dataset Preparation & Validation Script

Preserves `dataset_phase4/` completely untouched and creates `dataset_phase5_1/`:
  - `val` (160 images) and `test` (160 images) are copied IDENTICALLY from `dataset_phase4/`
    so every validation and held-out test comparison across yolo26n.pt, Phase 5, and Phase 5.1
    uses the exact same benchmark.
  - `train` is expanded from 1,039 images -> ~3,039 images using officially annotated
    COCO 2017 `train2017` scenes (disjoint from `val2017`), prioritizing `truck` and `motorcycle`
    balance plus dense road `car` + `person` scenes, alongside the 39 clean elevated
    VisDrone2019-DET-val train-split sequences.
  - Strict deduplication by MD5 and image_id/seq_id ensures zero leakage into `val` or `test`.

Outputs:
  - dataset_phase5_1/images/{train,val,test}/
  - dataset_phase5_1/labels/{train,val,test}/        (4-class: 0:person, 1:car, 2:motorcycle, 3:truck)
  - dataset_phase5_1/data.yaml
  - dataset_phase5_1/provenance_manifest.csv
  - dataset_phase5_1_coco80/                         (optional 80-class COCO-label hardlink view for preserved-head ablation)
"""

import csv
import hashlib
import json
import logging
import os
import random
import shutil
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Set, Tuple

import cv2

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("Phase51DatasetPrep")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOWNLOADS_DIR = PROJECT_ROOT / "dataset_downloads"
COCO_CACHE_DIR = DOWNLOADS_DIR / "coco_images"
PHASE4_DIR = PROJECT_ROOT / "dataset_phase4"
OUT_DIR = PROJECT_ROOT / "dataset_phase5_1"
OUT_COCO80_DIR = PROJECT_ROOT / "dataset_phase5_1_coco80"

SEED = 51
TARGET_COCO_TRAIN = 3000  # Expand COCO train2017 from 1,000 -> 3,000
CLASS_NAMES = {0: "person", 1: "car", 2: "motorcycle", 3: "truck"}
COCO_CAT_TO_CUSTOM = {1: 0, 3: 1, 4: 2, 8: 3}

# COCO 80-class official category ID -> contiguous 0..79 index map
COCO91_TO_80 = {}


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def select_expanded_coco_train(
    json_path: Path,
    existing_train_coco_ids: Set[int],
    forbidden_coco_ids: Set[int],
    target_total: int,
    seed: int,
) -> Tuple[List[Dict], Dict[int, List[Tuple]], Dict[int, List[Tuple]], Dict[int, str]]:
    """Selects 3,000 clean zero-iscrowd COCO train2017 images (retaining all 1,000 Phase 4 train IDs)."""
    global COCO91_TO_80
    data = json.loads(json_path.read_text(encoding="utf-8"))
    cats_sorted = sorted(data["categories"], key=lambda c: c["id"])
    COCO91_TO_80 = {c["id"]: idx for idx, c in enumerate(cats_sorted)}
    coco80_names = {idx: c["name"] for idx, c in enumerate(cats_sorted)}

    img_by_id = {im["id"]: im for im in data["images"]}
    anns_4cls = defaultdict(list)
    anns_all80 = defaultdict(list)
    crowd_target_imgs = set()

    for a in data["annotations"]:
        cid = a["category_id"]
        iid = a["image_id"]
        if not a.get("iscrowd", 0) and cid in COCO91_TO_80:
            anns_all80[iid].append(a)
        if cid in COCO_CAT_TO_CUSTOM:
            if a.get("iscrowd", 0):
                crowd_target_imgs.add(iid)
            else:
                anns_4cls[iid].append(a)

    # Filter new candidates: zero-iscrowd on target classes, >=2 target boxes, >=1 vehicle, not in val/test
    new_pool = []
    for iid, anns in anns_4cls.items():
        if iid in crowd_target_imgs or iid in forbidden_coco_ids or iid in existing_train_coco_ids:
            continue
        if len(anns) < 2:
            continue
        clss = {COCO_CAT_TO_CUSTOM[a["category_id"]] for a in anns}
        if 1 in clss or 2 in clss or 3 in clss:
            new_pool.append(iid)

    rng = random.Random(seed)
    truck_ids = [iid for iid in new_pool if any(COCO_CAT_TO_CUSTOM[a["category_id"]] == 3 for a in anns_4cls[iid])]
    moto_ids = [iid for iid in new_pool if any(COCO_CAT_TO_CUSTOM[a["category_id"]] == 2 for a in anns_4cls[iid])]
    carp_ids = [
        iid for iid in new_pool
        if any(COCO_CAT_TO_CUSTOM[a["category_id"]] == 1 for a in anns_4cls[iid])
        and any(COCO_CAT_TO_CUSTOM[a["category_id"]] == 0 for a in anns_4cls[iid])
    ]
    rng.shuffle(truck_ids)
    rng.shuffle(moto_ids)
    rng.shuffle(carp_ids)

    selected_ids: List[int] = sorted(iid for iid in existing_train_coco_ids if iid in img_by_id and anns_4cls[iid])
    seen: Set[int] = set(selected_ids)

    # Weighted round-robin favoring truck (weight 3), motorcycle (weight 2), car+person (weight 1)
    buckets = [truck_ids, truck_ids, truck_ids, moto_ids, moto_ids, carp_ids]
    bucket_pos = {id(truck_ids): 0, id(moto_ids): 0, id(carp_ids): 0}

    while len(selected_ids) < target_total:
        progressed = False
        for b in buckets:
            bid = id(b)
            while bucket_pos[bid] < len(b):
                cand = b[bucket_pos[bid]]
                bucket_pos[bid] += 1
                if cand not in seen:
                    seen.add(cand)
                    selected_ids.append(cand)
                    progressed = True
                    break
            if len(selected_ids) >= target_total:
                break
        if not progressed:
            break

    selected_imgs = [img_by_id[iid] for iid in selected_ids]
    boxes_4cls: Dict[int, List[Tuple]] = {}
    boxes_80cls: Dict[int, List[Tuple]] = {}

    for iid in selected_ids:
        im = img_by_id[iid]
        iw, ih = im["width"], im["height"]
        if iw <= 0 or ih <= 0:
            continue
        b4 = []
        for a in anns_4cls[iid]:
            x, y, bw, bh = a["bbox"]
            if bw <= 2 or bh <= 2:
                continue
            xc = max(0.0, min(1.0, (x + bw / 2.0) / iw))
            yc = max(0.0, min(1.0, (y + bh / 2.0) / ih))
            wn = max(0.0, min(1.0, bw / iw))
            hn = max(0.0, min(1.0, bh / ih))
            if wn > 0.0 and hn > 0.0:
                b4.append((COCO_CAT_TO_CUSTOM[a["category_id"]], xc, yc, wn, hn))
        boxes_4cls[iid] = b4

        b80 = []
        for a in anns_all80[iid]:
            x, y, bw, bh = a["bbox"]
            if bw <= 2 or bh <= 2:
                continue
            xc = max(0.0, min(1.0, (x + bw / 2.0) / iw))
            yc = max(0.0, min(1.0, (y + bh / 2.0) / ih))
            wn = max(0.0, min(1.0, bw / iw))
            hn = max(0.0, min(1.0, bh / ih))
            if wn > 0.0 and hn > 0.0:
                b80.append((COCO91_TO_80[a["category_id"]], xc, yc, wn, hn))
        boxes_80cls[iid] = b80

    return selected_imgs, boxes_4cls, boxes_80cls, coco80_names


def download_image(im: Dict, dest_dir: Path) -> Tuple[int, Path]:
    dest_path = dest_dir / im["file_name"]
    if dest_path.exists() and dest_path.stat().st_size > 1000:
        return im["id"], dest_path
    url = im.get("coco_url") or f"http://images.cocodataset.org/train2017/{im['file_name']}"
    for attempt in range(3):
        try:
            urllib.request.urlretrieve(url, dest_path)
            if dest_path.exists() and dest_path.stat().st_size > 1000:
                return im["id"], dest_path
        except Exception:
            if attempt == 2:
                raise
    return im["id"], dest_path


def main() -> None:
    COCO_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for root in (OUT_DIR, OUT_COCO80_DIR):
        for sp in ("train", "val", "test"):
            (root / "images" / sp).mkdir(parents=True, exist_ok=True)
            (root / "labels" / sp).mkdir(parents=True, exist_ok=True)

    # Read Phase 4 provenance manifest
    p4_rows = list(csv.DictReader(open(PHASE4_DIR / "provenance_manifest.csv", encoding="utf-8")))
    existing_train_coco_ids: Set[int] = set()
    forbidden_coco_ids: Set[int] = set()
    forbidden_md5s: Set[str] = set()

    for r in p4_rows:
        if r["split"] in ("val", "test"):
            forbidden_md5s.add(r["md5"])
            if r["source_dataset"] == "COCO-2017":
                forbidden_coco_ids.add(int(r["source_recording_or_id"].replace("coco_id_", "")))
        elif r["split"] == "train" and r["source_dataset"] == "COCO-2017":
            existing_train_coco_ids.add(int(r["source_recording_or_id"].replace("coco_id_", "")))

    # 1. Copy Phase 4 val and test verbatim so evaluation is 100% unchanged
    provenance_rows = []
    class_counts = defaultdict(Counter)
    image_counts = Counter()
    seen_train_hashes: Set[str] = set()

    for r in p4_rows:
        sp = r["split"]
        if sp in ("val", "test") or r["source_dataset"] == "VisDrone2019-DET-val":
            img_name = r["image_filename"]
            stem = Path(img_name).stem
            src_img = PHASE4_DIR / "images" / sp / img_name
            src_lbl = PHASE4_DIR / "labels" / sp / f"{stem}.txt"

            dst_img = OUT_DIR / "images" / sp / img_name
            dst_lbl = OUT_DIR / "labels" / sp / f"{stem}.txt"
            shutil.copy2(src_img, dst_img)
            shutil.copy2(src_lbl, dst_lbl)

            # Mirror into OUT_COCO80_DIR using COCO 80-class IDs {0:0, 1:2, 2:3, 3:7}
            link_or_copy(dst_img, OUT_COCO80_DIR / "images" / sp / img_name)
            c4_to_c80 = {0: 0, 1: 2, 2: 3, 3: 7}
            lines80 = []
            for ln in src_lbl.read_text(encoding="utf-8").splitlines():
                ps = ln.strip().split()
                if len(ps) == 5:
                    c4 = int(ps[0])
                    class_counts[sp][CLASS_NAMES[c4]] += 1
                    lines80.append(f"{c4_to_c80[c4]} {' '.join(ps[1:])}")
            (OUT_COCO80_DIR / "labels" / sp / f"{stem}.txt").write_text("\n".join(lines80) + ("\n" if lines80 else ""), encoding="utf-8")

            image_counts[sp] += 1
            provenance_rows.append(r)
            if sp == "train":
                seen_train_hashes.add(r["md5"])

    logger.info(f"Preserved val={image_counts['val']}, test={image_counts['test']}, VisDrone train={image_counts['train']}")

    # 2. Expand COCO train2017 from 1,000 -> 3,000
    logger.info(f"Selecting {TARGET_COCO_TRAIN} clean COCO train2017 images (disjoint from val/test)...")
    coco_imgs, boxes_4cls, boxes_80cls, coco80_names = select_expanded_coco_train(
        DOWNLOADS_DIR / "annotations" / "instances_train2017.json",
        existing_train_coco_ids=existing_train_coco_ids,
        forbidden_coco_ids=forbidden_coco_ids,
        target_total=TARGET_COCO_TRAIN,
        seed=SEED,
    )

    logger.info(f"Downloading/verifying {len(coco_imgs)} COCO train2017 JPEGs into cache...")
    downloaded: Dict[int, Path] = {}
    with ThreadPoolExecutor(max_workers=12) as ex:
        futures = {ex.submit(download_image, im, COCO_CACHE_DIR): im for im in coco_imgs}
        done = 0
        for fut in as_completed(futures):
            try:
                iid, p = fut.result()
                downloaded[iid] = p
            except Exception as e:
                logger.warning(f"Failed download {futures[fut]['file_name']}: {e}")
            done += 1
            if done % 500 == 0 or done == len(coco_imgs):
                logger.info(f"  COCO train2017 ready: {done}/{len(coco_imgs)}")

    for im in coco_imgs:
        iid = im["id"]
        src_p = downloaded.get(iid)
        if not src_p or not src_p.exists():
            continue
        digest = md5_file(src_p)
        if digest in forbidden_md5s or digest in seen_train_hashes:
            continue
        b4 = boxes_4cls.get(iid, [])
        b80 = boxes_80cls.get(iid, [])
        if not b4:
            continue
        seen_train_hashes.add(digest)

        out_name = f"coco_train2017_{iid:012d}.jpg"
        stem = Path(out_name).stem

        dst_img = OUT_DIR / "images" / "train" / out_name
        shutil.copy2(src_p, dst_img)
        (OUT_DIR / "labels" / "train" / f"{stem}.txt").write_text(
            "\n".join(f"{c} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}" for c, xc, yc, w, h in b4) + "\n",
            encoding="utf-8",
        )

        link_or_copy(dst_img, OUT_COCO80_DIR / "images" / "train" / out_name)
        (OUT_COCO80_DIR / "labels" / "train" / f"{stem}.txt").write_text(
            "\n".join(f"{c} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}" for c, xc, yc, w, h in b80) + "\n",
            encoding="utf-8",
        )

        image_counts["train"] += 1
        for c, *_ in b4:
            class_counts["train"][CLASS_NAMES[c]] += 1
        provenance_rows.append({
            "image_filename": out_name,
            "split": "train",
            "source_dataset": "COCO-2017",
            "original_split": "train2017",
            "source_recording_or_id": f"coco_id_{iid}",
            "license": "CC BY 4.0 (annotations) / Flickr Terms (images)",
            "num_boxes": len(b4),
            "md5": digest,
        })

    # Write data.yaml files
    (OUT_DIR / "data.yaml").write_text(
        f"# Phase 5.1 Leakage-Free Expanded Dataset (3,000 COCO train2017 + 39 VisDrone train; identical Phase 4 val/test)\n"
        f"path: {OUT_DIR.as_posix()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"test: images/test\n\n"
        f"nc: 4\n"
        f"names:\n"
        f"  0: person\n"
        f"  1: car\n"
        f"  2: motorcycle\n"
        f"  3: truck\n",
        encoding="utf-8",
    )

    coco80_names_yaml = "\n".join(f"  {k}: {v}" for k, v in sorted(coco80_names.items()))
    (OUT_COCO80_DIR / "data.yaml").write_text(
        f"# Phase 5.1 80-Class Head-Preservation View (hardlinks images from dataset_phase5_1)\n"
        f"path: {OUT_COCO80_DIR.as_posix()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"test: images/test\n\n"
        f"nc: 80\n"
        f"names:\n{coco80_names_yaml}\n",
        encoding="utf-8",
    )

    manifest_path = OUT_DIR / "provenance_manifest.csv"
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(provenance_rows[0].keys()))
        writer.writeheader()
        writer.writerows(provenance_rows)

    logger.info("=== Phase 5.1 Dataset Built ===")
    for sp in ("train", "val", "test"):
        logger.info(f"  {sp}: {image_counts[sp]} images | classes: {dict(class_counts[sp])}")


if __name__ == "__main__":
    main()
