"""
Phase 4 & 5: YOLO26n Transfer Learning Training Script

Reads `config/phase4_training.yaml` and runs either:
  - `--pilot`: 1-epoch hardware feasibility & timing benchmark (`runs/phase4_pilot`)
  - `--train`: Full fine-tuning run (to be executed in Phase 5 after approval)

Strict safeguards:
- Never overwrites `models/yolo26n.pt`.
- Validates dataset existence and `data.yaml` before launching training.
- Logs GPU peak VRAM, epoch time, and final best checkpoint path.
"""

import argparse
import logging
import shutil
import time
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("YOLO26nTrainer")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "phase4_training.yaml"


def load_config(cfg_path: Path) -> dict:
    with open(cfg_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def slice_coco80_checkpoint_to_4cls(src_ckpt: Path, dst_ckpt: Path) -> None:
    """Slices an 80-class COCO checkpoint's final Detect logit rows [0,2,3,7] into a 4-class model."""
    keep_indices = [0, 2, 3, 7]
    target_names = {0: "person", 1: "car", 2: "motorcycle", 3: "truck"}

    ckpt = torch.load(str(src_ckpt), map_location="cpu", weights_only=False)
    for key in ("model", "ema"):
        m = ckpt.get(key)
        if m is None:
            continue
        detect = m.model[-1]
        for attr in ("cv3", "one2one_cv3"):
            branches = getattr(detect, attr, None)
            if branches is None:
                continue
            for seq in branches:
                old_conv = seq[-1]
                new_conv = torch.nn.Conv2d(
                    old_conv.in_channels,
                    4,
                    kernel_size=old_conv.kernel_size,
                    stride=old_conv.stride,
                    padding=old_conv.padding,
                    bias=(old_conv.bias is not None),
                ).to(dtype=old_conv.weight.dtype, device=old_conv.weight.device)
                with torch.no_grad():
                    new_conv.weight.copy_(old_conv.weight[keep_indices])
                    if old_conv.bias is not None and new_conv.bias is not None:
                        new_conv.bias.copy_(old_conv.bias[keep_indices])
                seq[-1] = new_conv
        detect.nc = 4
        detect.no = 4 + detect.reg_max * 4
        m.nc = 4
        m.names = dict(target_names)
        if isinstance(getattr(m, "yaml", None), dict):
            m.yaml = dict(m.yaml)
            m.yaml["nc"] = 4
        if isinstance(getattr(m, "args", None), dict):
            m.args = dict(m.args)
    if isinstance(ckpt.get("train_args"), dict):
        ckpt["train_args"] = dict(ckpt["train_args"])
    dst_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, str(dst_ckpt))


def main() -> None:
    parser = argparse.ArgumentParser(description="YOLO26n Fine-Tuning Runner")
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG), help="Path to YAML training config")
    parser.add_argument("--pilot", action="store_true", help="Run short GPU stability pilot")
    parser.add_argument("--train", action="store_true", help="Execute full fine-tuning run")
    parser.add_argument("--resume", type=str, default=None, help="Resume training from a last.pt checkpoint path")
    parser.add_argument("--epochs", type=int, default=None, help="Override epoch count")
    parser.add_argument("--batch", type=int, default=None, help="Optional batch size override")
    parser.add_argument("--project", type=str, default=None, help="Override output project directory")
    parser.add_argument("--name", type=str, default=None, help="Override run name")
    parser.add_argument("--save-best-as", type=str, default=None, help="Copy best.pt checkpoint to this path")
    args = parser.parse_args()

    if not args.pilot and not args.train and not args.resume:
        parser.error("Specify --pilot, --train, or --resume <path/to/last.pt>.")

    cfg = load_config(Path(args.config))
    weights_path = PROJECT_ROOT / cfg["model"]
    data_yaml = PROJECT_ROOT / cfg["data"]
    if not weights_path.exists():
        raise FileNotFoundError(f"Base weights not found: {weights_path}")
    if not data_yaml.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {data_yaml}")

    use_cuda = torch.cuda.is_available()
    device = cfg.get("device", 0) if use_cuda else "cpu"
    batch_size = args.batch if args.batch is not None else cfg.get("batch", 8)

    if use_cuda:
        torch.cuda.reset_peak_memory_stats()
        gpu_name = torch.cuda.get_device_name(0)
        total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        logger.info(f"Training device: CUDA ({gpu_name}, {total_vram_gb:.2f} GB VRAM)")
    else:
        logger.warning("CUDA unavailable; falling back to CPU training.")

    if args.resume:
        resume_ckpt = PROJECT_ROOT / args.resume if not Path(args.resume).is_absolute() else Path(args.resume)
        logger.info(f"Resuming training from {resume_ckpt}...")
        model = YOLO(str(resume_ckpt))
        t0 = time.perf_counter()
        results = model.train(resume=True)
        elapsed_s = time.perf_counter() - t0
        peak_vram_mb = (torch.cuda.max_memory_allocated() / (1024 ** 2)) if use_cuda else 0.0
        logger.info(f"Resumed run completed in {elapsed_s:.2f}s | Peak Allocated PyTorch VRAM: {peak_vram_mb:.1f} MB")
        best_ckpt = resume_ckpt.parent / "best.pt"
        if args.save_best_as and best_ckpt.exists():
            dst = PROJECT_ROOT / args.save_best_as
            dst.parent.mkdir(parents=True, exist_ok=True)
            if cfg.get("slice_head_to_4cls", False):
                slice_coco80_checkpoint_to_4cls(best_ckpt, dst)
                logger.info(f"Sliced 80->4 class head and saved best checkpoint to {dst}")
            else:
                shutil.copy2(best_ckpt, dst)
                logger.info(f"Copied best checkpoint to {dst}")
        return

    model = YOLO(str(weights_path))
    epochs = args.epochs if args.epochs is not None else (3 if args.pilot else int(cfg.get("epochs", 40)))
    default_proj = "runs/phase5_finetune" if args.train else "runs/phase4_pilot"
    project_dir = str(PROJECT_ROOT / (args.project if args.project else (default_proj if args.pilot else cfg.get("project", "runs/phase5_finetune"))))
    run_name = args.name if args.name else ("pilot_3epochs" if args.pilot else cfg.get("name", "yolo26n_road_4cls"))
    warmup_ep = (min(1.5, float(cfg.get("warmup_epochs", 3.0))) if epochs > 1 else 0.0) if args.pilot else float(cfg.get("warmup_epochs", 3.0))

    logger.info(
        f"Starting {'PILOT' if args.pilot else 'FULL FINE-TUNING'}: "
        f"weights={weights_path.name}, data={data_yaml}, imgsz={cfg['imgsz']}, batch={batch_size}, epochs={epochs}, project={project_dir}/{run_name}"
    )

    t0 = time.perf_counter()
    results = model.train(
        data=str(data_yaml),
        epochs=epochs,
        patience=cfg.get("patience", 10),
        batch=batch_size,
        imgsz=cfg.get("imgsz", 640),
        device=device,
        workers=cfg.get("workers", 4),
        amp=cfg.get("amp", True),
        seed=cfg.get("seed", 42),
        deterministic=cfg.get("deterministic", True),
        optimizer=cfg.get("optimizer", "AdamW"),
        lr0=cfg.get("lr0", 0.001),
        lrf=cfg.get("lrf", 0.01),
        momentum=cfg.get("momentum", 0.937),
        weight_decay=cfg.get("weight_decay", 0.0005),
        warmup_epochs=warmup_ep,
        cos_lr=cfg.get("cos_lr", True),
        freeze=cfg.get("freeze", 0),
        hsv_h=cfg.get("hsv_h", 0.015),
        hsv_s=cfg.get("hsv_s", 0.5),
        hsv_v=cfg.get("hsv_v", 0.4),
        degrees=cfg.get("degrees", 0.0),
        translate=cfg.get("translate", 0.1),
        scale=cfg.get("scale", 0.4),
        fliplr=cfg.get("fliplr", 0.5),
        mosaic=cfg.get("mosaic", 0.8),
        close_mosaic=0 if args.pilot else cfg.get("close_mosaic", 8),
        project=project_dir,
        name=run_name,
        exist_ok=True,
        save=cfg.get("save", True),
        save_period=-1 if args.pilot else cfg.get("save_period", 5),
        val=cfg.get("val", True),
        plots=False if args.pilot else cfg.get("plots", True),
    )
    elapsed_s = time.perf_counter() - t0

    peak_vram_mb = (torch.cuda.max_memory_allocated() / (1024 ** 2)) if use_cuda else 0.0
    logger.info(f"Completed in {elapsed_s:.2f}s | Peak Allocated PyTorch VRAM: {peak_vram_mb:.1f} MB")

    best_ckpt = Path(project_dir) / run_name / "weights" / "best.pt"
    if args.save_best_as and best_ckpt.exists():
        dst = PROJECT_ROOT / args.save_best_as
        dst.parent.mkdir(parents=True, exist_ok=True)
        if cfg.get("slice_head_to_4cls", False):
            slice_coco80_checkpoint_to_4cls(best_ckpt, dst)
            logger.info(f"Sliced 80->4 class head and saved best checkpoint to {dst}")
        else:
            shutil.copy2(best_ckpt, dst)
            logger.info(f"Copied best checkpoint to {dst}")

    if args.pilot:
        full_epochs = int(cfg.get("epochs", 40))
        est_min = ((elapsed_s / max(1, epochs)) * full_epochs) / 60.0
        logger.info(f"Projected full training duration ({full_epochs} epochs): ~{est_min:.1f} minutes")


if __name__ == "__main__":
    main()
