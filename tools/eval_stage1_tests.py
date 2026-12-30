"""Evaluate one or more Stage 1 (`package` single-class YOLO11-seg) checkpoints
across all 5 Stage 1 test sets under `data/stage1_tests/`, computing:
  - Box & Mask mAP50, mAP50-95, Precision (P), Recall (R), F1
  - Per-source / per-scenario breakdown for every test set
  - Side-by-side comparison markdown report (`test_eval_report.md`) and JSON (`test_eval_results.json`)
  - Qualitative visual prediction-vs-GT comparison grids for each test set

Usage:
  python3 tools/eval_stage1_tests.py \
    --models accepted=runs/stage1_seg/yolo11s_768_accepted_merged_roi/weights/best.pt \
             prev_merged=runs/stage1_seg/yolo11s_768_merged_roi/weights/best.pt \
    --out-dir runs/stage1_seg/yolo11s_768_accepted_merged_roi/test_eval
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.cfg import get_cfg
from ultralytics.data.dataset import YOLODataset
from ultralytics.data.utils import check_det_dataset
from ultralytics.utils import nms, ops
from ultralytics.utils.metrics import SegmentMetrics, box_iou, mask_iou

ROOT = Path(__file__).resolve().parents[1]
TEST_SETS = [
    "test1_2d_heldout_roi",
    "test2_3d_heldout_roi",
    "test3_3d_unseen_yysf",
    "test4_sim_10scenarios",
    "test5_cp_maskrcnn_roi",
]


def match_predictions_matrix(pred_cls, gt_cls, iou_mat, iouv):
    correct = np.zeros((len(pred_cls), len(iouv)), dtype=bool)
    if len(pred_cls) == 0 or len(gt_cls) == 0:
        return correct
    correct_cls = gt_cls[:, None] == pred_cls[None, :]
    iou = (iou_mat * correct_cls).cpu().numpy()
    for i, thr in enumerate(iouv):
        matches = np.array(np.nonzero(iou >= thr)).T
        if matches.shape[0]:
            if matches.shape[0] > 1:
                matches = matches[iou[matches[:, 0], matches[:, 1]].argsort()[::-1]]
                matches = matches[np.unique(matches[:, 1], return_index=True)[1]]
                matches = matches[np.unique(matches[:, 0], return_index=True)[1]]
            correct[matches[:, 1], i] = True
    return correct


@torch.no_grad()
def eval_one_testset(
    model,
    device: torch.device,
    data_yaml: Path,
    imgsz: int,
    batch_size: int,
) -> dict[str, dict[str, float]]:
    data = check_det_dataset(str(data_yaml))
    cfg = get_cfg(overrides=dict(task="segment", imgsz=imgsz, conf=0.001, iou=0.6, rect=True))
    ds = YOLODataset(
        img_path=data["val"],
        imgsz=imgsz,
        batch_size=batch_size,
        augment=False,
        hyp=cfg,
        rect=True,
        stride=int(model.stride.max()),
        pad=0.5,
        task="segment",
        data=data,
    )
    loader = torch.utils.data.DataLoader(
        ds, batch_size=batch_size, shuffle=False, num_workers=4, collate_fn=YOLODataset.collate_fn
    )

    iouv = np.linspace(0.5, 0.95, 10)
    src_metrics: dict[str, SegmentMetrics] = {"all": SegmentMetrics(names={0: "package"})}
    src_counts: dict[str, list[int]] = {"all": [0, 0]}  # [n_imgs, n_gt]

    for batch in loader:
        imgs = batch["img"].to(device)
        imgs = (imgs.half() if device.type == "cuda" else imgs.float()).div_(255.0)
        raw = model(imgs)
        preds_t = raw[0]
        proto = raw[1][-1] if isinstance(raw[1], (tuple, list)) else raw[1]
        if isinstance(preds_t, (tuple, list)):
            preds_t, proto = preds_t[0], preds_t[-1]
        det_list = nms.non_max_suppression(preds_t.float(), conf_thres=0.001, iou_thres=0.6, nc=1, max_det=300)

        h, w = imgs.shape[2:]
        scale = torch.tensor([w, h, w, h], device=device, dtype=torch.float32)
        b_idx = batch["batch_idx"].to(device)
        gt_cls_all = batch["cls"].squeeze(1).to(device)
        gt_box_all = batch["bboxes"].to(device)
        gt_mask_all = batch["masks"].to(device).float()

        for si, det in enumerate(det_list):
            src = Path(batch["im_file"][si]).stem.split("_", 1)[0]
            m_sel = b_idx == si
            gt_cls = gt_cls_all[m_sel]
            gt_xyxy = ops.xywh2xyxy(gt_box_all[m_sel]) * scale
            n_gt = len(gt_cls)

            if n_gt:
                if gt_mask_all.shape[0] == len(b_idx) and gt_mask_all.max() <= 1.0:
                    gt_masks = gt_mask_all[m_sel]
                else:
                    gm = gt_mask_all[si]
                    gt_masks = (gm[None] == torch.arange(1, n_gt + 1, device=device)[:, None, None]).float()
            else:
                gt_masks = torch.zeros((0, *gt_mask_all.shape[-2:]), device=device)

            if len(det) and n_gt:
                p_box = det[:, :4].float()
                p_conf = det[:, 4].float()
                p_cls = det[:, 5].float()
                p_coeff = det[:, 6:].float()
                p_masks = ops.process_mask(proto[si].float(), p_coeff, p_box, shape=(h, w))

                iou_b = box_iou(gt_xyxy, p_box)
                if p_masks.shape[-2:] != gt_masks.shape[-2:]:
                    pm_s = torch.nn.functional.interpolate(
                        p_masks[None], gt_masks.shape[-2:], mode="bilinear", align_corners=False
                    )[0] > 0.5
                else:
                    pm_s = p_masks > 0.5
                iou_m = mask_iou(gt_masks.flatten(1), pm_s.float().flatten(1))
                tp_b = match_predictions_matrix(p_cls, gt_cls, iou_b, iouv)
                tp_m = match_predictions_matrix(p_cls, gt_cls, iou_m, iouv)
            else:
                p_conf = det[:, 4].float() if len(det) else torch.empty(0, device=device)
                p_cls = det[:, 5].float() if len(det) else torch.empty(0, device=device)
                tp_b = np.zeros((len(det), len(iouv)), dtype=bool)
                tp_m = np.zeros((len(det), len(iouv)), dtype=bool)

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
            src_counts["all"][0] += 1
            src_counts["all"][1] += n_gt
            if src not in src_metrics:
                src_metrics[src] = SegmentMetrics(names={0: "package"})
                src_counts[src] = [0, 0]
            src_metrics[src].update_stats(stat)
            src_counts[src][0] += 1
            src_counts[src][1] += n_gt

    out: dict[str, dict[str, float]] = {}
    for s in ["all", *sorted(k for k in src_metrics if k != "all")]:
        m = src_metrics[s]
        if not m.stats.get("target_cls"):
            continue
        m.process()
        r = m.results_dict
        pm = float(r["metrics/precision(M)"])
        rm = float(r["metrics/recall(M)"])
        f1m = (2 * pm * rm / (pm + rm)) if (pm + rm) > 0 else 0.0
        out[s] = {
            "n_imgs": src_counts[s][0],
            "n_gt": src_counts[s][1],
            "box_P": float(r["metrics/precision(B)"]),
            "box_R": float(r["metrics/recall(B)"]),
            "box_mAP50": float(r["metrics/mAP50(B)"]),
            "box_mAP50_95": float(r["metrics/mAP50-95(B)"]),
            "mask_P": pm,
            "mask_R": rm,
            "mask_F1": f1m,
            "mask_mAP50": float(r["metrics/mAP50(M)"]),
            "mask_mAP50_95": float(r["metrics/mAP50-95(M)"]),
        }
    return out


def save_qualitative_grid(yolo: YOLO, test_dir: Path, out_jpg: Path, imgsz: int, device: str, n_samples: int = 6) -> None:
    imgs = sorted((test_dir / "images" / "test").glob("*.jpg"))
    if not imgs:
        return
    idxs = np.linspace(0, len(imgs) - 1, min(n_samples, len(imgs)), dtype=int)
    palette = [(60, 230, 60), (255, 160, 40), (60, 210, 255), (220, 80, 240), (80, 120, 255), (240, 230, 60)]
    tiles = []
    for idx in idxs:
        p = imgs[int(idx)]
        im = cv2.imread(str(p))
        if im is None:
            continue
        res = yolo.predict(source=im, imgsz=imgsz, conf=0.25, iou=0.6, device=device, retina_masks=True, verbose=False)[0]
        vis = im.copy()
        ov = im.copy()
        n_pred = 0 if res.boxes is None else len(res.boxes)
        if n_pred > 0 and res.masks is not None:
            for k, poly in enumerate(res.masks.xy):
                if len(poly) >= 3:
                    pts = np.round(poly).astype(np.int32).reshape(-1, 1, 2)
                    col = palette[k % len(palette)]
                    cv2.fillPoly(ov, [pts], col)
                    cv2.polylines(vis, [pts], True, col, 2)
            cv2.addWeighted(ov, 0.35, vis, 0.65, 0, vis)
        lp = test_dir / "labels" / "test" / f"{p.stem}.txt"
        n_gt = sum(1 for l in lp.read_text(encoding="utf-8").splitlines() if l.strip()) if lp.is_file() else 0
        cv2.rectangle(vis, (0, 0), (vis.shape[1], 38), (15, 15, 15), -1)
        cv2.putText(vis, f"{p.stem[:30]} | gt={n_gt} pred={n_pred}", (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (100, 240, 255), 2)
        tiles.append(cv2.resize(vis, (640, 480)))
    if tiles:
        while len(tiles) < 6:
            tiles.append(np.zeros((480, 640, 3), dtype=np.uint8))
        grid = np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:6])])
        out_jpg.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_jpg), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 88])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="Pairs of name=path/to/best.pt")
    ap.add_argument("--tests-root", default=str(ROOT / "data" / "stage1_tests"))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--imgsz", type=int, default=768)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="0")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tests_root = Path(args.tests_root)
    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() and args.device != "cpu" else "cpu")

    model_specs: list[tuple[str, Path]] = []
    for item in args.models:
        k, v = item.split("=", 1)
        p = Path(v)
        assert p.is_file(), f"Missing checkpoint: {p}"
        model_specs.append((k, p))

    all_results: dict[str, dict[str, Any]] = {}

    for m_idx, (mname, wpath) in enumerate(model_specs):
        print(f"\n=== Evaluating model [{mname}]: {wpath} ===", flush=True)
        yolo = YOLO(str(wpath))
        model = yolo.model.float().to(device).eval()
        if device.type == "cuda":
            model.half()

        all_results[mname] = {"weights": str(wpath), "tests": {}}
        for tname in TEST_SETS:
            tdir = tests_root / tname
            tyaml = tdir / "data.yaml"
            t0 = time.time()
            res = eval_one_testset(model, device, tyaml, args.imgsz, args.batch)
            dt = time.time() - t0
            all_results[mname]["tests"][tname] = res
            a = res["all"]
            print(
                f"  {tname:<24} | imgs={a['n_imgs']:4d} gt={a['n_gt']:5d} | "
                f"box50={a['box_mAP50']:.4f} box={a['box_mAP50_95']:.4f} | "
                f"mask50={a['mask_mAP50']:.4f} mask={a['mask_mAP50_95']:.4f} | "
                f"P={a['mask_P']:.4f} R={a['mask_R']:.4f} ({dt:.1f}s)",
                flush=True,
            )
            # Save qualitative prediction grids for the primary (first) model
            if m_idx == 0:
                save_qualitative_grid(yolo, tdir, out_dir / "vis" / f"{tname}_pred.jpg", args.imgsz, args.device)

    (out_dir / "test_eval_results.json").write_text(json.dumps(all_results, indent=2, ensure_ascii=False), encoding="utf-8")

    # Build Markdown report
    lines = ["# Stage 1 Test Suite Evaluation Report", ""]
    for mname, wpath in model_specs:
        lines.append(f"- **`{mname}`**: `{wpath}`")
    lines.extend(["", "## Overall Comparison Across 5 Stage 1 Test Sets", ""])

    if len(model_specs) >= 2:
        m0, m1 = model_specs[0][0], model_specs[1][0]
        lines.append(
            f"| Test Set | Imgs | GT | {m0} Box50 | {m0} Mask50 | {m0} Mask50-95 | {m0} P / R | {m1} Mask50 | {m1} Mask50-95 | Δ Mask50-95 |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for tname in TEST_SETS:
            r0 = all_results[m0]["tests"][tname]["all"]
            r1 = all_results[m1]["tests"][tname]["all"]
            dm = r0["mask_mAP50_95"] - r1["mask_mAP50_95"]
            lines.append(
                f"| `{tname}` | {r0['n_imgs']} | {r0['n_gt']} | {r0['box_mAP50']:.4f} | **{r0['mask_mAP50']:.4f}** | "
                f"**{r0['mask_mAP50_95']:.4f}** | {r0['mask_P']:.3f} / {r0['mask_R']:.3f} | "
                f"{r1['mask_mAP50']:.4f} | {r1['mask_mAP50_95']:.4f} | {dm:+.4f} |"
            )
    else:
        m0 = model_specs[0][0]
        lines.append("| Test Set | Imgs | GT | Box mAP50 | Box mAP50-95 | Mask mAP50 | Mask mAP50-95 | Mask P | Mask R | Mask F1 |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for tname in TEST_SETS:
            r0 = all_results[m0]["tests"][tname]["all"]
            lines.append(
                f"| `{tname}` | {r0['n_imgs']} | {r0['n_gt']} | {r0['box_mAP50']:.4f} | {r0['box_mAP50_95']:.4f} | "
                f"**{r0['mask_mAP50']:.4f}** | **{r0['mask_mAP50_95']:.4f}** | {r0['mask_P']:.4f} | {r0['mask_R']:.4f} | {r0['mask_F1']:.4f} |"
            )

    # Detailed per-source breakdown for primary model
    primary = model_specs[0][0]
    lines.extend(["", f"## Per-Source / Per-Scenario Breakdown (`{primary}`)", ""])
    for tname in TEST_SETS:
        res = all_results[primary]["tests"][tname]
        lines.append(f"### `{tname}`")
        lines.append("| Source | Imgs | GT | Box mAP50 | Box mAP50-95 | Mask mAP50 | Mask mAP50-95 | Mask P | Mask R |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for s, v in res.items():
            tag = "**ALL**" if s == "all" else f"`{s}`"
            lines.append(
                f"| {tag} | {v['n_imgs']} | {v['n_gt']} | {v['box_mAP50']:.4f} | {v['box_mAP50_95']:.4f} | "
                f"{v['mask_mAP50']:.4f} | {v['mask_mAP50_95']:.4f} | {v['mask_P']:.4f} | {v['mask_R']:.4f} |"
            )
        lines.append("")

    report_md = "\n".join(lines)
    (out_dir / "test_eval_report.md").write_text(report_md, encoding="utf-8")
    print(f"\nSaved report -> {out_dir / 'test_eval_report.md'}")


if __name__ == "__main__":
    main()
