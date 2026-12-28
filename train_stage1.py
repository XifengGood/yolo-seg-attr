"""Train & evaluate Stage 1 single-class `package` instance segmentation (YOLO11s-seg).

After training finishes, automatically runs:
  - Per-source (aq / cx / d3 / nc / ext) box & mask mAP50 / mAP50-95 evaluation
  - FP16 batch=1 GPU forward latency benchmark
  - Optional simplified ONNX export (--export-onnx)

Examples:
  .\\.env\\python.exe train_stage1.py --model yolo11s-seg.pt --imgsz 768 --epochs 100 --batch 16 --export-onnx
  .\\.env\\python.exe train_stage1.py --eval-only runs\\stage1_seg\\yolo11s_768_pkg\\weights\\best.pt --export-onnx
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.cfg import get_cfg
from ultralytics.data.dataset import YOLODataset
from ultralytics.data.utils import check_det_dataset
from ultralytics.utils import nms, ops
from ultralytics.utils.metrics import SegmentMetrics, box_iou, mask_iou

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent
SOURCES = ["aq", "cx", "d3", "nc", "ext"]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Train Stage 1 single-class package segmentation model")
    ap.add_argument("--model", default="yolo11s-seg.pt", help="Base YOLO-seg model or weights")
    ap.add_argument("--data", default=str(ROOT / "data" / "v2_stage1_seg" / "data.yaml"))
    ap.add_argument("--imgsz", type=int, default=768)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="0")
    ap.add_argument("--lr0", type=float, default=0.005)
    ap.add_argument("--degrees", type=float, default=90.0)
    ap.add_argument("--copy-paste", type=float, default=0.3)
    ap.add_argument("--erasing", type=float, default=0.0)
    ap.add_argument("--close-mosaic", type=int, default=15)
    ap.add_argument("--project", default=str(ROOT / "runs" / "stage1_seg"))
    ap.add_argument("--name", default="yolo11s_768_pkg")
    ap.add_argument("--exist-ok", action="store_true")
    ap.add_argument("--bench-iters", type=int, default=100)
    ap.add_argument("--export-onnx", action="store_true", help="Export simplified ONNX after training/eval")
    ap.add_argument("--eval-only", default="", help="Skip training and evaluate this .pt checkpoint directly")
    return ap.parse_args()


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
def evaluate_per_source(weights_path: Path, data_yaml: str, imgsz: int, batch_size: int, device_str: str, bench_iters: int) -> None:
    device = torch.device(f"cuda:{device_str}" if torch.cuda.is_available() and device_str != "cpu" else "cpu")
    yolo = YOLO(str(weights_path))
    model = yolo.model.float().to(device).eval()
    if device.type == "cuda":
        model.half()

    data = check_det_dataset(data_yaml)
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
        ds, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=YOLODataset.collate_fn
    )

    iouv = np.linspace(0.5, 0.95, 10)
    src_metrics: dict[str, SegmentMetrics] = {"all": SegmentMetrics(names={0: "package"})}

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
            if src not in src_metrics:
                src_metrics[src] = SegmentMetrics(names={0: "package"})
            src_metrics[src].update_stats(stat)

    ordered_srcs = ["all", *sorted(k for k in src_metrics if k != "all")]
    col_w = max(8, max(len(s) for s in ordered_srcs) + 2)
    print("\n=== Stage 1 Single-Class `package` mAP (by source) ===")
    print(f"{'source':<{col_w}} {'box_mAP50':>10} {'box_mAP':>10} {'mask_mAP50':>11} {'mask_mAP':>10}")
    for s in ordered_srcs:
        m = src_metrics[s]
        if not m.stats.get("target_cls"):
            continue
        m.process()
        r = m.results_dict
        print(
            f"{s:<{col_w}} {r['metrics/mAP50(B)']:10.4f} {r['metrics/mAP50-95(B)']:10.4f} "
            f"{r['metrics/mAP50(M)']:11.4f} {r['metrics/mAP50-95(M)']:10.4f}"
        )

    if device.type == "cuda" and bench_iters > 0:
        dummy = torch.randn(1, 3, imgsz, imgsz, device=device, dtype=torch.half)
        for _ in range(15):
            _ = model(dummy)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(bench_iters):
            _ = model(dummy)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0 / bench_iters
        print(f"\n=== GPU Latency (PyTorch FP16, batch=1, imgsz={imgsz}, {torch.cuda.get_device_name(device)}) ===")
        print(f"Forward pass: {ms:.2f} ms  ({1000.0 / ms:.1f} FPS)")


def export_onnx_model(weights_path: Path, imgsz: int) -> None:
    import onnx
    import onnxslim

    yolo = YOLO(str(weights_path))
    model = yolo.model.float().eval()
    model.fuse()
    head = model.model[-1]
    head.export = True
    head.dynamic = False

    out_path = weights_path.with_suffix(".onnx")
    dummy = torch.zeros(1, 3, imgsz, imgsz, dtype=torch.float32)
    with torch.no_grad():
        out0, out1 = model(dummy)
    print(f"Exporting ONNX: output0={tuple(out0.shape)}, output1={tuple(out1.shape)}")

    torch.onnx.export(
        model,
        dummy,
        str(out_path),
        opset_version=17,
        input_names=["images"],
        output_names=["output0", "output1"],
        do_constant_folding=True,
        dynamo=False,
    )
    m = onnx.load(str(out_path))
    onnx.checker.check_model(m)
    m = onnxslim.slim(m)
    onnx.save(m, str(out_path))
    onnx.checker.check_model(m)
    print(f"Saved valid simplified ONNX: {out_path} ({out_path.stat().st_size / (1024 * 1024):.2f} MB)")


def main() -> None:
    args = parse_args()
    if args.eval_only:
        best_pt = Path(args.eval_only)
    else:
        # Skip online yolo11n.pt / Arial.ttf downloads (avoids GitHub curl hangs in offline/slow networks)
        import shutil
        import ultralytics.engine.trainer as _utrainer
        import ultralytics.utils as _uutils
        import ultralytics.utils.checks as _uchecks

        _utrainer.check_amp = lambda model: True
        _uchecks.check_amp = lambda model: True
        _arial = _uutils.USER_CONFIG_DIR / "Arial.ttf"
        if not _arial.exists():
            for _cand in (
                Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
                Path("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"),
            ):
                if _cand.exists():
                    _arial.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(_cand, _arial)
                    break

        yolo = YOLO(args.model)
        yolo.train(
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
        best_pt = Path(yolo.trainer.save_dir) / "weights" / "best.pt"

    evaluate_per_source(best_pt, args.data, args.imgsz, args.batch, args.device, args.bench_iters)
    if args.export_onnx:
        export_onnx_model(best_pt, args.imgsz)


if __name__ == "__main__":
    main()
