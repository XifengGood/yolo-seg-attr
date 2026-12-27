"""Detailed evaluation for 5-class 2-attribute YOLO11-seg:
  - Overall & per-class mask/box mAP50, mAP50-95
  - Per-source (aq / cx / d3 / nc) mask mAP50, mAP50-95
  - Per-attribute (broken / roll) AP, best F1, precision/recall, optimal threshold (overall + per-source)
  - FP16 GPU inference latency benchmark

Usage:
  .\\.env\\python.exe eval.py --weights runs\\attr_seg\\yolo11m_768\\weights\\best.pt --imgsz 768
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from ultralytics.cfg import get_cfg
from ultralytics.data.utils import check_det_dataset
from ultralytics.utils import ops
from ultralytics.utils.metrics import SegmentMetrics, box_iou, mask_iou

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from attr_seg import ATTR_NAMES, AttrSegmentationValidator, AttrYOLODataset  # noqa: E402
from attr_seg.trainer import compute_binary_ap_f1  # noqa: E402

CLASS_NAMES = ["bag", "box", "mail", "bubble_bag", "bubble_box"]
SOURCES = ["aq", "cx", "d3", "nc", "ext"]


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="Path to trained best.pt / last.pt")
    ap.add_argument("--data", default=str(ROOT / "data" / "yolo" / "data.yaml"))
    ap.add_argument("--imgsz", type=int, default=768)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--iou", type=float, default=0.6)
    ap.add_argument("--device", default="0")
    ap.add_argument("--bench-iters", type=int, default=100)
    return ap.parse_args()


def match_predictions_matrix(pred_cls, gt_cls, iou_mat, iouv):
    """Return boolean match matrix (N_pred, len(iouv)) matching Ultralytics ap_per_class."""
    correct = np.zeros((len(pred_cls), len(iouv)), dtype=bool)
    if len(pred_cls) == 0 or len(gt_cls) == 0:
        return correct
    correct_cls = gt_cls[:, None] == pred_cls[None, :]
    iou = (iou_mat * correct_cls).cpu().numpy()
    for i, thr in enumerate(iouv):
        matches = np.nonzero(iou >= thr)
        matches = np.array(matches).T
        if matches.shape[0]:
            if matches.shape[0] > 1:
                matches = matches[iou[matches[:, 0], matches[:, 1]].argsort()[::-1]]
                matches = matches[np.unique(matches[:, 1], return_index=True)[1]]
                matches = matches[np.unique(matches[:, 0], return_index=True)[1]]
            correct[matches[:, 1], i] = True
    return correct


@torch.no_grad()
def main():
    args = parse_args()
    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() and args.device != "cpu" else "cpu")

    ckpt = torch.load(args.weights, map_location="cpu", weights_only=False)
    model = (ckpt.get("ema") or ckpt["model"]).float().to(device).eval()
    if device.type == "cuda":
        model.half()

    data = check_det_dataset(args.data)
    class_names = [data["names"][i] for i in sorted(data["names"].keys())]
    cfg = get_cfg(overrides=dict(task="segment", imgsz=args.imgsz, conf=args.conf, iou=args.iou, rect=True))
    ds = AttrYOLODataset(
        img_path=data["val"],
        imgsz=args.imgsz,
        batch_size=args.batch,
        augment=False,
        hyp=cfg,
        rect=True,
        stride=int(model.stride.max()),
        pad=0.5,
        task="segment",
        data=data,
        rfs_t=0.0,
    )
    loader = torch.utils.data.DataLoader(ds, batch_size=args.batch, shuffle=False, num_workers=0, collate_fn=AttrYOLODataset.collate_fn)

    val_helper = AttrSegmentationValidator(args=cfg)
    val_helper.nc = len(class_names)
    val_helper.end2end = getattr(model.model[-1], "end2end", False)
    val_helper._nm = getattr(model.model[-1], "nm", 32)
    val_helper.process = ops.process_mask

    iouv = np.linspace(0.5, 0.95, 10)
    src_metrics = {s: SegmentMetrics(names={i: n for i, n in enumerate(class_names)}) for s in ["all", *SOURCES]}
    attr_records: dict[str, list[tuple[np.ndarray, np.ndarray]]] = defaultdict(list)

    for batch in loader:
        imgs = batch["img"].to(device)
        imgs = (imgs.half() if device.type == "cuda" else imgs.float()).div_(255.0)
        preds_raw = model(imgs)
        preds = val_helper.postprocess(preds_raw)

        h, w = imgs.shape[2:]
        scale = torch.tensor([w, h, w, h], device=device, dtype=torch.float32)
        b_idx = batch["batch_idx"].to(device)
        gt_cls_all = batch["cls"].squeeze(1).to(device)
        gt_box_all = batch["bboxes"].to(device)
        gt_mask_all = batch["masks"].to(device).float()
        gt_attr_all = batch["attrs"].cpu().numpy()

        for si, pred in enumerate(preds):
            src = Path(batch["im_file"][si]).stem.split("_")[0]
            m_sel = b_idx == si
            gt_cls = gt_cls_all[m_sel]
            gt_xyxy = ops.xywh2xyxy(gt_box_all[m_sel]) * scale
            gt_attrs = gt_attr_all[m_sel.cpu().numpy()]
            n_gt = len(gt_cls)

            # Handle both overlap_mask=True (B, mh, mw) and overlap_mask=False (N_gt_batch, mh, mw)
            if n_gt:
                if gt_mask_all.shape[0] == len(b_idx) and gt_mask_all.max() <= 1.0:
                    gt_masks = gt_mask_all[m_sel]
                else:
                    gm = gt_mask_all[si]
                    gt_masks = (gm[None] == torch.arange(1, n_gt + 1, device=device)[:, None, None]).float()
            else:
                gt_masks = torch.zeros((0, *gt_mask_all.shape[-2:]), device=device)

            p_box = pred["bboxes"].float()
            p_conf = pred["conf"].float()
            p_cls = pred["cls"].float()
            p_masks = pred["masks"].float()
            p_attrs = pred["attrs"].float().cpu().numpy()

            if len(p_cls) and n_gt:
                iou_b = box_iou(gt_xyxy, p_box)
                # Downsample pred masks to gt_masks size for fast mask IoU
                if p_masks.shape[-2:] != gt_masks.shape[-2:]:
                    pm_s = torch.nn.functional.interpolate(p_masks[None], gt_masks.shape[-2:], mode="bilinear", align_corners=False)[0] > 0.5
                else:
                    pm_s = p_masks > 0.5
                iou_m = mask_iou(gt_masks.flatten(1), pm_s.float().flatten(1))
                tp_b = match_predictions_matrix(p_cls, gt_cls, iou_b, iouv)
                tp_m = match_predictions_matrix(p_cls, gt_cls, iou_m, iouv)

                # Attribute matching (IoU >= 0.5, ordered by confidence)
                order = torch.argsort(p_conf, descending=True)
                iou_pg = iou_b.T[order]  # (N_pred, N_gt)
                used = set()
                for pi_i in range(len(order)):
                    bg = int(iou_pg[pi_i].argmax().item())
                    if iou_pg[pi_i, bg].item() >= 0.5 and bg not in used:
                        used.add(bg)
                        oi = int(order[pi_i].item())
                        attr_records["all"].append((gt_attrs[bg], p_attrs[oi]))
                        attr_records[src].append((gt_attrs[bg], p_attrs[oi]))
            else:
                tp_b = np.zeros((len(p_cls), len(iouv)), dtype=bool)
                tp_m = np.zeros((len(p_cls), len(iouv)), dtype=bool)

            stat = {
                "tp": tp_b,
                "tp_m": tp_m,
                "conf": p_conf.cpu().numpy(),
                "pred_cls": p_cls.cpu().numpy(),
                "target_cls": gt_cls.cpu().numpy(),
                "target_img": np.unique(gt_cls.cpu().numpy()),
                "im_name": Path(batch["im_file"][si]).name,
            }
            src_metrics["all"].update_stats(stat)
            if src in src_metrics:
                src_metrics[src].update_stats(stat)

    # ---------- Print report ----------
    print("\n=== Segmentation & Detection mAP (by source) ===")
    print(f"{'source':<8} {'box_mAP50':>10} {'box_mAP':>10} {'mask_mAP50':>11} {'mask_mAP':>10}")
    for s in ["all", *SOURCES]:
        m = src_metrics[s]
        m.process()
        r = m.results_dict
        print(f"{s:<8} {r['metrics/mAP50(B)']:10.4f} {r['metrics/mAP50-95(B)']:10.4f} "
              f"{r['metrics/mAP50(M)']:11.4f} {r['metrics/mAP50-95(M)']:10.4f}")

    print("\n=== Per-class Mask mAP (all sources) ===")
    m_all = src_metrics["all"]
    print(f"{'class':<12} {'mask_mAP50':>11} {'mask_mAP50-95':>14} {'box_mAP50':>10}")
    for i, cname in enumerate(class_names):
        if i in m_all.ap_class_index:
            idx = int(np.where(m_all.ap_class_index == i)[0][0])
            print(f"{cname:<12} {m_all.seg.ap50[idx]:11.4f} {m_all.seg.ap[idx]:14.4f} {m_all.box.ap50[idx]:10.4f}")
        else:
            print(f"{cname:<12} {'n/a':>11} {'n/a':>14} {'n/a':>10}")

    print("\n=== Attribute Metrics (matched IoU>=0.5) ===")
    print(f"{'source':<8} {'attr':<8} {'pos/n':>10} {'AP':>8} {'best_F1':>8} {'P':>7} {'R':>7} {'best_thr':>9}")
    for s in ["all", *SOURCES]:
        recs = attr_records.get(s, [])
        if not recs:
            continue
        yt = np.stack([r[0] for r in recs], axis=0)
        ys = np.stack([r[1] for r in recs], axis=0)
        for k, aname in enumerate(ATTR_NAMES):
            res = compute_binary_ap_f1(yt[:, k], ys[:, k])
            print(f"{s:<8} {aname:<8} {res['pos']:>4}/{res['n']:<5} {res['ap']:8.4f} {res['f1']:8.4f} "
                  f"{res['p']:7.3f} {res['r']:7.3f} {res['thr']:9.3f}")

    # ---------- Latency benchmark ----------
    if device.type == "cuda" and args.bench_iters > 0:
        dummy = torch.randn(1, 3, args.imgsz, args.imgsz, device=device, dtype=torch.half)
        for _ in range(15):
            _ = model(dummy)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(args.bench_iters):
            _ = model(dummy)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0 / args.bench_iters
        print(f"\n=== GPU Latency (PyTorch FP16, batch=1, imgsz={args.imgsz}, {torch.cuda.get_device_name(device)}) ===")
        print(f"Forward pass: {ms:.2f} ms  ({1000.0 / ms:.1f} FPS)")


if __name__ == "__main__":
    main()
