"""Train Stage 2 v1: 4-channel RGBM multi-task parcel attribute network.

Example:
  .\\.env\\python.exe train_stage2.py --manifest data\\v2_stage2_gold\\manifest.jsonl
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.stage2.dataset import Stage2RGBMDataset, compute_sample_weights, load_manifest  # noqa: E402
from src.stage2.metrics import evaluate_predictions  # noqa: E402
from src.stage2.model import Stage2AttrNet, Stage2OnnxWrapper  # noqa: E402
from src.stage2.schema import (  # noqa: E402
    BINARY_ATTRS,
    IMAGENET_MEAN,
    IMAGENET_STD,
    MAT_TO_IDX,
    MATERIAL_TYPES,
    NUM_MAT,
    NUM_PKG,
    OUTPUT_DIM,
    PACKAGE_TYPES,
    PKG_TO_IDX,
)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_class_weights(values: list[int], num_classes: int, lo: float = 0.5, hi: float = 4.0) -> torch.Tensor:
    cnt = Counter(values)
    nonzero = [cnt[i] for i in range(num_classes) if cnt[i] > 0]
    mean_c = float(np.mean(nonzero)) if nonzero else 1.0
    w = []
    for i in range(num_classes):
        if cnt[i] == 0:
            w.append(1.0)
        else:
            val = math.sqrt(mean_c / float(cnt[i]))
            w.append(float(np.clip(val, lo, hi)))
    return torch.tensor(w, dtype=torch.float32)


def compute_pos_weight(values: list[bool], lo: float = 1.0, hi: float = 6.0) -> float:
    pos = sum(1 for v in values if v)
    neg = len(values) - pos
    if pos == 0:
        return 1.0
    return float(np.clip(math.sqrt(float(neg) / float(pos)), lo, hi))


def focal_bce_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    pos_weight: float = 1.0,
    gamma: float = 2.0,
    reduction: str = "mean",
) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    probs = torch.sigmoid(logits)
    pt = targets * probs + (1.0 - targets) * (1.0 - probs)
    focal = ((1.0 - pt).clamp(min=0.0) ** gamma) * bce
    if pos_weight != 1.0:
        w = torch.where(targets > 0.5, torch.full_like(targets, pos_weight), torch.ones_like(targets))
        focal = focal * w
    if reduction == "none":
        return focal
    return focal.mean()


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.99) -> None:
        self.decay = decay
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.decay
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            src = msd[k].detach()
            if v.dtype.is_floating_point:
                v.mul_(d).add_(src, alpha=1.0 - d)
            else:
                v.copy_(src)


def compute_loss_bundle(
    out: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    ce_pkg: nn.CrossEntropyLoss,
    ce_mat: nn.CrossEntropyLoss,
    pos_weights: dict[str, float],
    reduction: str = "mean",
) -> dict[str, torch.Tensor]:
    l_pkg = F.cross_entropy(
        out["package_type"],
        batch["package_type"],
        weight=ce_pkg.weight,
        label_smoothing=ce_pkg.label_smoothing,
        reduction=reduction,
    )
    l_mat = F.cross_entropy(
        out["material_type"],
        batch["material_type"],
        weight=ce_mat.weight,
        label_smoothing=ce_mat.label_smoothing,
        reduction=reduction,
    )
    l_occ = focal_bce_with_logits(out["occluded"], batch["occluded"], pos_weight=pos_weights["occluded"], reduction=reduction)
    l_dmg = focal_bce_with_logits(out["damage"], batch["damage"], pos_weight=pos_weights["damage"], reduction=reduction)
    l_def = focal_bce_with_logits(out["deformed"], batch["deformed"], pos_weight=pos_weights["deformed"], reduction=reduction)
    total = 1.0 * l_pkg + 1.0 * l_mat + 0.8 * l_occ + 1.0 * l_dmg + 1.0 * l_def
    return {"total": total, "pkg": l_pkg, "mat": l_mat, "occ": l_occ, "dmg": l_dmg, "def": l_def}


@torch.no_grad()
def predict_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    ce_pkg: nn.CrossEntropyLoss,
    ce_mat: nn.CrossEntropyLoss,
    pos_weights: dict[str, float],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray, float]:
    model.eval()
    keys = ("package_type", "material_type", "occluded", "damage", "deformed")
    t_buf = {k: [] for k in keys}
    l_buf = {k: [] for k in keys}
    loss_buf: list[np.ndarray] = []

    use_amp = device.type == "cuda"
    for batch in loader:
        x = batch["input"].to(device, non_blocking=True)
        bt = {k: batch[k].to(device, non_blocking=True) for k in keys}
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            out = model(x)
            losses = compute_loss_bundle(out, bt, ce_pkg, ce_mat, pos_weights, reduction="none")
        for k in keys:
            t_buf[k].append(bt[k].cpu().numpy())
            l_buf[k].append(out[k].float().cpu().numpy())
        loss_buf.append(losses["total"].float().cpu().numpy())

    targets = {k: np.concatenate(t_buf[k], axis=0) for k in keys}
    logits = {k: np.concatenate(l_buf[k], axis=0) for k in keys}
    inst_losses = np.concatenate(loss_buf, axis=0)
    return targets, logits, inst_losses, float(inst_losses.mean())


def lr_factor(epoch: int, total_epochs: int, warmup_epochs: int = 5) -> float:
    if epoch < warmup_epochs:
        return float(epoch + 1) / float(max(1, warmup_epochs))
    progress = float(epoch - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))
    return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * progress))


def benchmark_fp16_latency(
    model: Stage2AttrNet,
    imgsz: int,
    device: torch.device,
    batches: tuple[int, ...] = (1, 8, 16),
    warmup: int = 50,
    iters: int = 200,
) -> dict[str, dict[str, float]]:
    if device.type != "cuda":
        return {}
    wrapper = Stage2OnnxWrapper(copy.deepcopy(model)).to(device).eval().half()
    res: dict[str, dict[str, float]] = {}
    with torch.no_grad():
        for b in batches:
            x = torch.randn(b, 4, imgsz, imgsz, device=device, dtype=torch.float16)
            for _ in range(warmup):
                _ = wrapper(x)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(iters):
                _ = wrapper(x)
            torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0 / float(iters)
            res[f"B={b}"] = {
                "ms_per_batch": round(dt_ms, 3),
                "ms_per_inst": round(dt_ms / float(b), 3),
            }
    return res


def format_confusion_md(cm: list[list[int]], names: tuple[str, ...]) -> list[str]:
    hdr = "| true \\ pred | " + " | ".join(names) + " |"
    sep = "|---|" + "|".join("---:" for _ in names) + "|"
    rows = [hdr, sep]
    for i, nm in enumerate(names):
        rows.append(f"| `{nm}` | " + " | ".join(str(v) for v in cm[i]) + " |")
    return rows


def write_eval_report(
    out_path: Path,
    args: argparse.Namespace,
    best_epoch: int,
    best_tag: str,
    metrics: dict[str, Any],
    per_source: dict[str, dict[str, Any]],
    latency: dict[str, dict[str, float]],
    top_errors: list[dict[str, Any]],
    onnx_size_mb: float,
) -> None:
    lines = [
        "# Stage 2 v1 Evaluation Report (4-Channel RGBM Multi-Task)",
        "",
        f"- Backbone: `{args.backbone}` (ImageNet1K V1 pretrained, zero-init 4th mask channel)",
        f"- Input: `(4, {args.imgsz}, {args.imgsz})`, `context_scale={args.context_scale}`",
        f"- Best checkpoint: epoch **{best_epoch}** (`{best_tag}`), composite score = **{metrics['composite_score']:.4f}**",
        f"- ONNX: `best.onnx` ({onnx_size_mb:.2f} MB, opset 17, dynamic batch)",
        "",
        "## Overall Validation Summary",
        "| head | metric | value |",
        "|---|---|---:|",
        f"| `package_type` | Accuracy / Macro-F1 ({metrics['package_type']['observed_classes']} obs cls) | {metrics['package_type']['accuracy']:.4f} / **{metrics['package_type']['macro_f1']:.4f}** |",
        f"| `material_type` | Accuracy / Macro-F1 ({metrics['material_type']['observed_classes']} obs cls) | {metrics['material_type']['accuracy']:.4f} / **{metrics['material_type']['macro_f1']:.4f}** |",
    ]
    for bk in BINARY_ATTRS:
        bm = metrics["binary"][bk]
        lines.append(
            f"| `{bk}` | AP / ROC-AUC / F1@0.50 / F1@opt({bm['opt_threshold']:.2f}) | "
            f"**{bm['ap']:.4f}** / {bm['roc_auc']:.4f} / {bm['f1_050']:.4f} / **{bm['f1_opt']:.4f}** (pos={bm['support_pos']}/{bm['support_total']}) |"
        )

    lines.extend(["", "## Per-Source Breakdown"])
    lines.append("| source | n | pkg Acc/F1 | mat Acc/F1 | occ AP/F1@opt | dmg AP (pos) | def AP (pos) |")
    lines.append("|---|---:|---|---|---|---|---|")
    for src, sm in sorted(per_source.items()):
        lines.append(
            f"| `{src}` | {sm['n']} | "
            f"{sm['package_type']['accuracy']:.3f}/{sm['package_type']['macro_f1']:.3f} | "
            f"{sm['material_type']['accuracy']:.3f}/{sm['material_type']['macro_f1']:.3f} | "
            f"{sm['binary']['occluded']['ap']:.3f}/{sm['binary']['occluded']['f1_opt']:.3f} | "
            f"{sm['binary']['damage']['ap']:.3f} ({sm['binary']['damage']['support_pos']}) | "
            f"{sm['binary']['deformed']['ap']:.3f} ({sm['binary']['deformed']['support_pos']}) |"
        )

    lines.extend(["", "## `package_type` Per-Class", "| class | precision | recall | F1 | support |", "|---|---:|---:|---:|---:|"])
    for nm, d in metrics["package_type"]["per_class"].items():
        lines.append(f"| `{nm}` | {d['precision']:.4f} | {d['recall']:.4f} | {d['f1']:.4f} | {d['support']} |")
    lines.extend(["", "### Confusion Matrix (`package_type`)", *format_confusion_md(metrics["package_type"]["confusion_matrix"], PACKAGE_TYPES)])

    lines.extend(["", "## `material_type` Per-Class", "| class | precision | recall | F1 | support |", "|---|---:|---:|---:|---:|"])
    for nm, d in metrics["material_type"]["per_class"].items():
        lines.append(f"| `{nm}` | {d['precision']:.4f} | {d['recall']:.4f} | {d['f1']:.4f} | {d['support']} |")
    lines.extend(["", "### Confusion Matrix (`material_type`)", *format_confusion_md(metrics["material_type"]["confusion_matrix"], MATERIAL_TYPES)])

    lines.extend(["", "## Binary Optimal Thresholds", "| attr | opt_thr | P | R | F1 | TP | FP | FN |", "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for bk in BINARY_ATTRS:
        ao = metrics["binary"][bk]["at_opt"]
        lines.append(f"| `{bk}` | {ao['threshold']:.2f} | {ao['precision']:.4f} | {ao['recall']:.4f} | {ao['f1']:.4f} | {ao['tp']} | {ao['fp']} | {ao['fn']} |")

    if latency:
        lines.extend(["", "## RTX 5080 FP16 PyTorch Latency", "| batch | ms / batch | ms / instance |", "|---|---:|---:|"])
        for bkey, lv in latency.items():
            lines.append(f"| `{bkey}` | {lv['ms_per_batch']:.3f} | {lv['ms_per_inst']:.3f} |")

    lines.extend(["", "## Top-15 Highest-Loss Validation Errors"])
    lines.append("| # | loss | src | image | id | pkg (gt→pred) | mat (gt→pred) | occ (gt/p) | dmg (gt/p) | def (gt/p) |")
    lines.append("|---:|---:|---|---|---:|---|---|---|---|---|")
    for rank, e in enumerate(top_errors, start=1):
        lines.append(
            f"| {rank} | {e['loss']:.2f} | `{e['source']}` | `{e['file']}` | {e['id']} | "
            f"{e['pkg_gt']}→{e['pkg_pred']} | {e['mat_gt']}→{e['mat_pred']} | "
            f"{int(e['occ_gt'])}/{e['occ_p']:.2f} | {int(e['dmg_gt'])}/{e['dmg_p']:.2f} | {int(e['def_gt'])}/{e['def_p']:.2f} |"
        )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(ROOT / "data" / "v2_stage2_gold" / "manifest.jsonl"))
    ap.add_argument("--backbone", default="convnext_tiny")
    ap.add_argument("--imgsz", type=int, default=224)
    ap.add_argument("--context-scale", type=float, default=1.45)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--backbone-lr-mult", type=float, default=0.2)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--drop-rate", type=float, default=0.2)
    ap.add_argument("--ema-decay", type=float, default=0.99)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--torch-home", default=str(ROOT / "models" / "torch_cache"))
    ap.add_argument("--out-dir", default=str(ROOT / "runs" / "stage2" / "convnext_tiny_v1"))
    args = ap.parse_args()

    os.environ["TORCH_HOME"] = str(Path(args.torch_home).resolve())
    seed_everything(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | TORCH_HOME: {os.environ['TORCH_HOME']}")

    train_recs = load_manifest(args.manifest, split="train")
    val_recs = load_manifest(args.manifest, split="val")
    print(f"Loaded manifest: train={len(train_recs)} insts, val={len(val_recs)} insts")

    train_ds = Stage2RGBMDataset(train_recs, ROOT, img_size=args.imgsz, context_scale=args.context_scale, augment=True, cache_images=True, seed=args.seed)
    val_ds = Stage2RGBMDataset(val_recs, ROOT, img_size=args.imgsz, context_scale=args.context_scale, augment=False, cache_images=True, seed=args.seed)

    sample_weights = compute_sample_weights(train_recs)
    sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(train_recs), replacement=True)

    train_loader = DataLoader(train_ds, batch_size=args.batch, sampler=sampler, num_workers=0, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))

    # Loss weights computed strictly from train split
    w_pkg = compute_class_weights([PKG_TO_IDX[r["attributes"]["package_type"]] for r in train_recs], NUM_PKG).to(device)
    w_mat = compute_class_weights([MAT_TO_IDX[r["attributes"]["material_type"]] for r in train_recs], NUM_MAT).to(device)
    ce_pkg = nn.CrossEntropyLoss(weight=w_pkg, label_smoothing=0.05)
    ce_mat = nn.CrossEntropyLoss(weight=w_mat, label_smoothing=0.05)
    pos_weights = {bk: compute_pos_weight([bool(r["attributes"][bk]) for r in train_recs]) for bk in BINARY_ATTRS}
    print(f"CE pkg weights: {w_pkg.tolist()}")
    print(f"CE mat weights: {w_mat.tolist()}")
    print(f"Focal BCE pos_weights: {pos_weights}")

    model = Stage2AttrNet(backbone_name=args.backbone, pretrained=True, drop_rate=args.drop_rate).to(device)
    ema = ModelEMA(model, decay=args.ema_decay)

    pgs = model.param_groups(lr=args.lr, backbone_lr_mult=args.backbone_lr_mult, weight_decay=args.weight_decay)
    base_lrs = [pg["lr"] for pg in pgs]
    optimizer = torch.optim.AdamW(pgs)

    hist_rows: list[dict[str, Any]] = []
    best_score = -1.0
    best_epoch = -1
    best_tag = "raw"
    best_state: dict[str, torch.Tensor] | None = None
    best_metrics: dict[str, Any] = {}

    t_start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        fac = lr_factor(epoch - 1, args.epochs, warmup_epochs=5)
        for pg, blr in zip(optimizer.param_groups, base_lrs):
            pg["lr"] = blr * fac

        model.train()
        tr_loss_sum = 0.0
        n_batches = 0
        use_amp = device.type == "cuda"
        for batch in train_loader:
            x = batch["input"].to(device, non_blocking=True)
            bt = {
                k: batch[k].to(device, non_blocking=True)
                for k in ("package_type", "material_type", "occluded", "damage", "deformed")
            }
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                out = model(x)
                losses = compute_loss_bundle(out, bt, ce_pkg, ce_mat, pos_weights, reduction="mean")
                loss = losses["total"]
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch {epoch}: {loss.item()}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            ema.update(model)
            tr_loss_sum += float(loss.detach().cpu())
            n_batches += 1

        tr_loss = tr_loss_sum / max(1, n_batches)

        # Evaluate raw and EMA weights
        raw_t, raw_l, _, raw_vloss = predict_loader(model, val_loader, device, ce_pkg, ce_mat, pos_weights)
        raw_m = evaluate_predictions(raw_t, raw_l)

        ema_t, ema_l, _, ema_vloss = predict_loader(ema.ema, val_loader, device, ce_pkg, ce_mat, pos_weights)
        ema_m = evaluate_predictions(ema_t, ema_l)

        if ema_m["composite_score"] >= raw_m["composite_score"]:
            cur_tag, cur_m, cur_vloss, cur_model = "ema", ema_m, ema_vloss, ema.ema
        else:
            cur_tag, cur_m, cur_vloss, cur_model = "raw", raw_m, raw_vloss, model

        improved = cur_m["composite_score"] > best_score
        if improved:
            best_score = cur_m["composite_score"]
            best_epoch = epoch
            best_tag = cur_tag
            best_metrics = cur_m
            best_state = {k: v.detach().cpu().clone() for k, v in cur_model.state_dict().items()}

        row = {
            "epoch": epoch,
            "lr_head": round(optimizer.param_groups[-1]["lr"], 7),
            "train_loss": round(tr_loss, 4),
            "val_loss": round(cur_vloss, 4),
            "chosen": cur_tag,
            "score": cur_m["composite_score"],
            "pkg_f1": cur_m["package_type"]["macro_f1"],
            "mat_f1": cur_m["material_type"]["macro_f1"],
            "occ_f1_opt": cur_m["binary"]["occluded"]["f1_opt"],
            "dmg_ap": cur_m["binary"]["damage"]["ap"],
            "def_ap": cur_m["binary"]["deformed"]["ap"],
        }
        hist_rows.append(row)
        mark = " *BEST*" if improved else ""
        print(
            f"[Ep {epoch:02d}/{args.epochs}] lr={row['lr_head']:.2e} tr={tr_loss:.4f} va={cur_vloss:.4f} ({cur_tag}) "
            f"score={row['score']:.4f} | pkg={row['pkg_f1']:.3f} mat={row['mat_f1']:.3f} "
            f"occ={row['occ_f1_opt']:.3f} dmgAP={row['dmg_ap']:.3f} defAP={row['def_ap']:.3f}{mark}",
            flush=True,
        )

    elapsed = time.perf_counter() - t_start
    print(f"\nTraining finished in {elapsed:.1f}s. Best epoch={best_epoch} ({best_tag}) score={best_score:.4f}")

    # Save history.csv
    hist_path = out_dir / "history.csv"
    with hist_path.open("w", newline="", encoding="utf-8") as fout:
        writer = csv.DictWriter(fout, fieldnames=list(hist_rows[0].keys()))
        writer.writeheader()
        writer.writerows(hist_rows)

    schema_meta = {
        "package_type": list(PACKAGE_TYPES),
        "material_type": list(MATERIAL_TYPES),
        "binary_attrs": list(BINARY_ATTRS),
        "output_dim": OUTPUT_DIM,
        "imgsz": args.imgsz,
        "context_scale": args.context_scale,
        "mean": list(IMAGENET_MEAN),
        "std": list(IMAGENET_STD),
        "backbone": args.backbone,
    }
    opt_thresholds = {bk: best_metrics["binary"][bk]["opt_threshold"] for bk in BINARY_ATTRS}

    torch.save(
        {
            "state_dict": model.state_dict(),
            "ema_state_dict": ema.ema.state_dict(),
            "epoch": args.epochs,
            "schema": schema_meta,
            "args": vars(args),
        },
        out_dir / "last.pt",
    )

    assert best_state is not None
    model.load_state_dict(best_state)
    torch.save(
        {
            "state_dict": best_state,
            "epoch": best_epoch,
            "tag": best_tag,
            "schema": schema_meta,
            "opt_thresholds": opt_thresholds,
            "metrics": best_metrics,
            "args": vars(args),
        },
        out_dir / "best.pt",
    )

    # Detailed final evaluation on best checkpoint (overall + per-source + top errors)
    targets, logits, inst_losses, val_loss_best = predict_loader(model, val_loader, device, ce_pkg, ce_mat, pos_weights)
    final_metrics = evaluate_predictions(targets, logits)

    per_source: dict[str, dict[str, Any]] = {}
    for src in sorted({r["source"] for r in val_recs}):
        idxs = np.array([i for i, r in enumerate(val_recs) if r["source"] == src], dtype=np.int64)
        st = {k: v[idxs] for k, v in targets.items()}
        sl = {k: v[idxs] for k, v in logits.items()}
        sm = evaluate_predictions(st, sl)
        sm["n"] = int(len(idxs))
        per_source[src] = sm

    # Top-15 highest-loss val errors
    order = np.argsort(-inst_losses)[:15]
    top_errors: list[dict[str, Any]] = []
    for i in order:
        r = val_recs[int(i)]
        p_occ = float(1.0 / (1.0 + math.exp(-np.clip(logits["occluded"][i], -30.0, 30.0))))
        p_dmg = float(1.0 / (1.0 + math.exp(-np.clip(logits["damage"][i], -30.0, 30.0))))
        p_def = float(1.0 / (1.0 + math.exp(-np.clip(logits["deformed"][i], -30.0, 30.0))))
        top_errors.append({
            "loss": round(float(inst_losses[i]), 3),
            "source": r["source"],
            "file": Path(r["image_path"]).name,
            "id": r["id"],
            "pkg_gt": PACKAGE_TYPES[int(targets["package_type"][i])],
            "pkg_pred": PACKAGE_TYPES[int(logits["package_type"][i].argmax())],
            "mat_gt": MATERIAL_TYPES[int(targets["material_type"][i])],
            "mat_pred": MATERIAL_TYPES[int(logits["material_type"][i].argmax())],
            "occ_gt": bool(targets["occluded"][i] >= 0.5),
            "occ_p": round(p_occ, 3),
            "dmg_gt": bool(targets["damage"][i] >= 0.5),
            "dmg_p": round(p_dmg, 3),
            "def_gt": bool(targets["deformed"][i] >= 0.5),
            "def_p": round(p_def, 3),
        })

    # Export ONNX
    onnx_path = out_dir / "best.onnx"
    wrapper = Stage2OnnxWrapper(copy.deepcopy(model)).to("cpu").eval()
    dummy = torch.randn(1, 4, args.imgsz, args.imgsz, dtype=torch.float32)
    torch.onnx.export(
        wrapper,
        dummy,
        str(onnx_path),
        dynamo=False,
        opset_version=17,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
    )
    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)
    onnx_size_mb = onnx_path.stat().st_size / (1024.0 * 1024.0)
    print(f"ONNX exported & verified -> {onnx_path} ({onnx_size_mb:.2f} MB)")

    # FP16 latency benchmark
    latency = benchmark_fp16_latency(model, args.imgsz, device)
    print(f"FP16 Latency: {latency}")

    full_metrics = {
        "best_epoch": best_epoch,
        "best_tag": best_tag,
        "val_loss": round(val_loss_best, 4),
        "elapsed_sec": round(elapsed, 1),
        "onnx_size_mb": round(onnx_size_mb, 2),
        "opt_thresholds": opt_thresholds,
        "schema": schema_meta,
        "overall": final_metrics,
        "per_source": per_source,
        "latency_fp16_cuda": latency,
        "top_errors": top_errors,
    }
    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(full_metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    report_path = out_dir / "eval_report.md"
    write_eval_report(
        report_path,
        args,
        best_epoch,
        best_tag,
        final_metrics,
        per_source,
        latency,
        top_errors,
        onnx_size_mb,
    )
    print(f"Saved metrics.json -> {metrics_path}")
    print(f"Saved eval_report.md -> {report_path}")


if __name__ == "__main__":
    main()
