"""Train YOLO11-seg + 2-attribute head on the 5-class 2-attribute package dataset.

Examples:
  # Smoke test (2 epochs, fast sanity check)
  .\\.env\\python.exe train.py --epochs 2 --batch 8 --imgsz 640 --name smoke

  # Full baseline on RTX 5080 (targets RTX 5060 <50ms deployment)
  .\\.env\\python.exe train.py --model yolo11m-seg.yaml --weights yolo11m-seg.pt --imgsz 768 --epochs 120 --batch 16
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = str(ROOT / "src")
sys.path.insert(0, SRC)
os.environ["PYTHONPATH"] = SRC + os.pathsep + os.environ.get("PYTHONPATH", "")

from attr_seg import AttrSegmentationTrainer  # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser(description="Train 5-class 2-attribute YOLO11-seg model")
    ap.add_argument("--model", default="yolo11m-seg.yaml", help="Model architecture YAML (e.g. yolo11s-seg.yaml, yolo11m-seg.yaml)")
    ap.add_argument("--weights", default="yolo11m-seg.pt", help="Pretrained weights path or '' to train from scratch")
    ap.add_argument("--data", default=str(ROOT / "data" / "yolo" / "data.yaml"), help="Path to data.yaml")
    ap.add_argument("--imgsz", type=int, default=768, help="Input image size (640 / 768 / 896)")
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="0")
    ap.add_argument("--lr0", type=float, default=0.005)
    ap.add_argument("--attr-gain", type=float, default=1.0, help="Loss weight for attribute branch")
    ap.add_argument("--pos-weight", type=float, nargs=2, default=[15.0, 15.0], metavar=("BROKEN", "ROLL"),
                    help="BCE pos_weight for (broken, roll)")
    ap.add_argument("--rfs-t", type=float, default=0.05, help="Repeat Factor Sampling threshold (0 to disable)")
    ap.add_argument("--rfs-max", type=int, default=5, help="Max repeat factor per image")
    ap.add_argument("--copy-paste", type=float, default=0.3, help="Copy-paste augmentation probability")
    ap.add_argument("--degrees", type=float, default=90.0, help="Random rotation degrees (top-down conveyor)")
    ap.add_argument("--erasing", type=float, default=0.0, help="Random erasing probability (0 preserves small broken regions)")
    ap.add_argument("--close-mosaic", type=int, default=15)
    ap.add_argument("--project", default=str(ROOT / "runs" / "attr_seg"))
    ap.add_argument("--name", default="yolo11m_768")
    ap.add_argument("--exist-ok", action="store_true")
    return ap.parse_args()


def main():
    args = parse_args()
    overrides = dict(
        task="segment",
        mode="train",
        model=args.model,
        data=args.data,
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        optimizer="AdamW",
        lr0=args.lr0,
        lrf=0.01,
        cos_lr=True,
        warmup_epochs=3.0,
        # Top-down conveyor augmentations + strong minority boost
        degrees=args.degrees,
        flipud=0.5,
        fliplr=0.5,
        hsv_h=0.015,
        hsv_s=0.6,
        hsv_v=0.4,
        erasing=args.erasing,
        scale=0.5,
        mosaic=1.0,
        copy_paste=args.copy_paste,
        close_mosaic=args.close_mosaic,
        overlap_mask=True,
        mask_ratio=4,
        project=args.project,
        name=args.name,
        exist_ok=args.exist_ok,
        plots=True,
    )

    weights = args.weights.strip()
    if weights.lower() in ("", "none", "null"):
        weights = ""
    elif not Path(weights).exists():
        # Let ultralytics attempt download if online; otherwise user can pass --weights none
        from ultralytics.utils.downloads import attempt_download_asset
        weights = attempt_download_asset(weights)

    trainer = AttrSegmentationTrainer(
        overrides=overrides,
        attr_gain=args.attr_gain,
        attr_pos_weight=tuple(args.pos_weight),
        rfs_t=args.rfs_t,
        rfs_max=args.rfs_max,
        pretrained_weights=weights or None,
    )
    trainer.train()


if __name__ == "__main__":
    main()
