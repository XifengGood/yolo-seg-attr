"""End-to-end Stage 1 (YOLO11s-seg) + Stage 2 (4-ch RGBM ConvNeXt) inference & visualization.

Usage:
  python3 tools/infer_pipeline.py \
    --stage1 runs/stage1_seg/yolo11s_768_5src_roi/weights/best.pt \
    --stage2 runs/stage2/convnext_tiny_5src_cs120/best.pt \
    --source data/test \
    --out-dir runs/pipeline_test/5src_s1_s2
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from ultralytics import YOLO
import ultralytics.utils as _uutils

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.stage2.crop import extract_rgbm_crop  # noqa: E402
from src.stage2.model import Stage2AttrNet  # noqa: E402
from src.stage2.schema import MATERIAL_TYPES, PACKAGE_TYPES  # noqa: E402

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Distinct color per package_type (BGR)
PKG_COLORS = {
    "box": (60, 220, 60),         # green
    "bag": (255, 165, 40),        # blue-sky
    "mail": (60, 220, 255),       # yellow
    "cylindrical": (220, 80, 240),# magenta
    "irregular": (80, 120, 255),  # orange-red
}


def ensure_local_font() -> None:
    arial = _uutils.USER_CONFIG_DIR / "Arial.ttf"
    if not arial.exists():
        for cand in (
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
            Path("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"),
        ):
            if cand.exists():
                arial.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(cand, arial)
                break


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def extract_clean_contours(
    mask_f: np.ndarray,
    img_w: int,
    img_h: int,
    min_rel_area: float = 0.05,
    min_abs_area: float = 24.0,
) -> list[np.ndarray]:
    """Extract clean external polygon contours from a binary mask without bridge lines."""
    m_bin = (mask_f > 0.5).astype(np.uint8)
    if m_bin.shape[0] != img_h or m_bin.shape[1] != img_w:
        m_bin = cv2.resize(m_bin, (img_w, img_h), interpolation=cv2.INTER_NEAREST)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    m_clean = cv2.morphologyEx(m_bin, cv2.MORPH_OPEN, kernel)
    if int(m_clean.sum()) < 16:
        m_clean = m_bin

    contours, _ = cv2.findContours(m_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []

    scored = []
    for c in contours:
        pts = c.reshape(-1, 2).astype(np.float32)
        if len(pts) < 3:
            continue
        area = float(cv2.contourArea(pts))
        if area >= min_abs_area:
            scored.append((area, pts))
    if not scored:
        return []

    scored.sort(key=lambda x: -x[0])
    max_area = scored[0][0]
    thr = max(min_abs_area, max_area * min_rel_area)
    return [pts for area, pts in scored if area >= thr]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage1", required=True)
    ap.add_argument("--stage2", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--imgsz", type=int, default=768)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.6)
    ap.add_argument("--dmg-thr", type=float, default=-1.0, help="Override damage threshold (<0 uses checkpoint opt_thr)")
    ap.add_argument("--device", default="0")
    args = ap.parse_args()

    ensure_local_font()
    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() and args.device != "cpu" else "cpu")

    # Load Stage 1
    s1 = YOLO(args.stage1)

    # Load Stage 2
    ckpt = torch.load(args.stage2, map_location="cpu", weights_only=False)
    schema = ckpt["schema"]
    opt_thr = ckpt.get("opt_thresholds", {"damage": 0.5})
    dmg_thr = args.dmg_thr if args.dmg_thr >= 0 else float(opt_thr.get("damage", 0.5))
    s2_imgsz = int(schema["imgsz"])
    context_scale = float(schema["context_scale"])
    backbone = str(schema["backbone"])

    s2 = Stage2AttrNet(backbone_name=backbone, pretrained=False, drop_rate=0.0, img_size=s2_imgsz)
    sd = {k: v for k, v in ckpt["state_dict"].items() if not k.startswith("def_head.")}
    s2.load_state_dict(sd, strict=True)
    s2.to(device).eval()

    src_path = Path(args.source)
    imgs = [src_path] if src_path.is_file() else sorted(p for p in src_path.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS)
    out_dir = Path(args.out_dir)
    vis_dir = out_dir / "vis"
    vis_dir.mkdir(parents=True, exist_ok=True)

    all_results: list[dict[str, Any]] = []
    use_amp = device.type == "cuda"

    for img_p in imgs:
        im_bgr = cv2.imread(str(img_p))
        if im_bgr is None:
            continue
        im_rgb = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2RGB)
        h, w = im_bgr.shape[:2]

        t0 = time.perf_counter()
        res = s1.predict(
            source=im_bgr,
            imgsz=args.imgsz,
            conf=args.conf,
            iou=args.iou,
            device=args.device,
            retina_masks=True,
            verbose=False,
        )[0]
        t_s1 = (time.perf_counter() - t0) * 1000.0

        boxes = res.boxes
        masks = res.masks
        n = 0 if boxes is None else len(boxes)

        insts_out: list[dict[str, Any]] = []
        t_s2 = 0.0
        if n > 0 and masks is not None:
            conf_arr = boxes.conf.cpu().numpy()
            xyxy_arr = boxes.xyxy.cpu().numpy()
            masks_np = masks.data.cpu().numpy()

            # Sort top-to-bottom, left-to-right
            order = sorted(range(n), key=lambda i: (round(float(xyxy_arr[i][1]) / 60), float(xyxy_arr[i][0])))
            valid_items = []
            crops = []
            for i in order:
                if i < len(masks_np):
                    c_list = extract_clean_contours(masks_np[i], w, h)
                    if c_list:
                        main_pts = c_list[0]
                        crops.append(
                            extract_rgbm_crop(
                                img_rgb=im_rgb,
                                poly_xy=main_pts,
                                out_size=s2_imgsz,
                                context_scale=context_scale,
                                augment=False,
                            )
                        )
                        valid_items.append((i, float(conf_arr[i]), xyxy_arr[i], c_list))

            if crops:
                t1 = time.perf_counter()
                x = torch.from_numpy(np.stack(crops, axis=0)).to(device)
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    out = s2(x)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t_s2 = (time.perf_counter() - t1) * 1000.0

                pkg_probs = _softmax(out["package_type"].float().cpu().numpy())
                mat_probs = _softmax(out["material_type"].float().cpu().numpy())
                dmg_p = _sigmoid(out["damage"].float().cpu().numpy())

                for rank, (_, det_conf, xyxy, c_list) in enumerate(valid_items):
                    pi = int(pkg_probs[rank].argmax())
                    mi = int(mat_probs[rank].argmax())
                    pkg_name = PACKAGE_TYPES[pi]
                    mat_name = MATERIAL_TYPES[mi]
                    p_pkg = float(pkg_probs[rank, pi])
                    p_mat = float(mat_probs[rank, mi])
                    p_dmg = float(dmg_p[rank])
                    is_dmg = p_dmg >= dmg_thr
                    insts_out.append({
                        "rank": rank + 1,
                        "det_conf": round(det_conf, 3),
                        "bbox": [round(float(v), 1) for v in xyxy],
                        "package_type": pkg_name,
                        "pkg_conf": round(p_pkg, 3),
                        "material_type": mat_name,
                        "mat_conf": round(p_mat, 3),
                        "damage": is_dmg,
                        "damage_prob": round(p_dmg, 3),
                        "_contours": c_list,
                    })

        # Draw visualization (each contour independently -> no bridge lines)
        vis = im_bgr.copy()
        overlay = im_bgr.copy()
        for ins in insts_out:
            col = (0, 60, 255) if ins["damage"] else PKG_COLORS.get(ins["package_type"], (200, 200, 200))
            polys_i = [np.round(pts).astype(np.int32).reshape(-1, 1, 2) for pts in ins["_contours"]]
            cv2.fillPoly(overlay, polys_i, col)
        cv2.addWeighted(overlay, 0.32, vis, 0.68, 0.0, vis)

        for ins in insts_out:
            col = (0, 60, 255) if ins["damage"] else PKG_COLORS.get(ins["package_type"], (200, 200, 200))
            polys_i = [np.round(pts).astype(np.int32).reshape(-1, 1, 2) for pts in ins["_contours"]]
            cv2.polylines(vis, polys_i, True, col, 2, cv2.LINE_AA)

            # Label at main polygon centroid
            M = cv2.moments(polys_i[0])
            if M["m00"] > 1e-3:
                cx, cy = int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])
            else:
                x1, y1, x2, y2 = ins["bbox"]
                cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)

            dmg_tag = f" DMG({ins['damage_prob']:.2f})" if ins["damage"] else ""
            l1 = f"#{ins['rank']} {ins['package_type']}/{ins['material_type']}{dmg_tag}"
            l2 = f"s1:{ins['det_conf']:.2f} p:{ins['pkg_conf']:.2f} m:{ins['mat_conf']:.2f}"
            (tw1, th1), _ = cv2.getTextSize(l1, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            (tw2, th2), _ = cv2.getTextSize(l2, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            bw = max(tw1, tw2) + 8
            bh = th1 + th2 + 12
            tx = max(4, min(w - bw - 4, cx - bw // 2))
            ty = max(40, min(h - bh - 4, cy - bh // 2))
            cv2.rectangle(vis, (tx, ty), (tx + bw, ty + bh), (15, 15, 15), -1)
            cv2.rectangle(vis, (tx, ty), (tx + bw, ty + bh), col, 1)
            cv2.putText(vis, l1, (tx + 4, ty + th1 + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2, cv2.LINE_AA)
            cv2.putText(vis, l2, (tx + 4, ty + th1 + th2 + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (210, 210, 210), 1, cv2.LINE_AA)

        cv2.rectangle(vis, (0, 0), (w, 34), (15, 15, 15), -1)
        banner = f"{img_p.name} | {w}x{h} | inst={len(insts_out)} | s1={t_s1:.1f}ms s2={t_s2:.1f}ms (cs={context_scale}, dmg_thr={dmg_thr:.2f})"
        cv2.putText(vis, banner, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (100, 240, 255), 2, cv2.LINE_AA)

        out_img = vis_dir / img_p.name
        cv2.imwrite(str(out_img), vis, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

        clean_insts = [{k: v for k, v in ins.items() if k != "_contours"} for ins in insts_out]
        all_results.append({
            "file": img_p.name,
            "width": w,
            "height": h,
            "s1_ms": round(t_s1, 2),
            "s2_ms": round(t_s2, 2),
            "instances": clean_insts,
        })

        print(f"\n[{img_p.name}] {w}x{h} | inst={len(clean_insts)} | s1={t_s1:.1f}ms s2={t_s2:.1f}ms")
        for ins in clean_insts:
            dmg_s = f" DMG={ins['damage_prob']:.2f}" if ins["damage"] else f" dmg={ins['damage_prob']:.2f}"
            print(
                f"  #{ins['rank']:2d} det={ins['det_conf']:.2f} | "
                f"pkg={ins['package_type']:<11}({ins['pkg_conf']:.2f}) | "
                f"mat={ins['material_type']:<9}({ins['mat_conf']:.2f}) |{dmg_s}"
            )

    (out_dir / "preds.json").write_text(json.dumps(all_results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved vis -> {vis_dir}")
    print(f"Saved json -> {out_dir / 'preds.json'}")


if __name__ == "__main__":
    main()
