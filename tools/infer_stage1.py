"""Run Stage 1 single-class `package` segmentation inference on one or more image
directories, saving:
  - Per-instance distinctly colored mask/polygon visualizations (`vis/*.jpg`)
  - Standard YOLO-seg prediction labels (`labels/*.txt`)
  - Per-image summary CSV (`summary.csv`)
  - Compact contact-sheet overview pages (`overview_*.jpg`) and `index.html` gallery

Usage:
  python3 tools/infer_stage1.py \
    --weights runs/stage1_seg/yolo11s_768_25x100_roi/weights/best.pt \
    --sources /home/oddeye/data/AI-Dataset/12222 /home/oddeye/data/AI-Dataset/2026-12-01-xiaohe \
    --out-dir runs/stage1_seg/yolo11s_768_25x100_roi/predict
"""
from __future__ import annotations

import argparse
import csv
import html
import shutil
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO
import ultralytics.utils as _uutils

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Distinct high-contrast BGR palette for separating adjacent instances clearly
PALETTE_BGR = [
    (60, 230, 60),    # green
    (255, 160, 40),   # sky/blue
    (60, 210, 255),   # yellow
    (220, 80, 240),   # magenta
    (80, 120, 255),   # orange-red
    (240, 230, 60),   # cyan
    (160, 255, 120),  # mint
    (180, 120, 255),  # pink
    (60, 160, 220),   # amber
    (255, 100, 140),  # violet
]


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


def draw_predictions(img_bgr: np.ndarray, result, title: str) -> tuple[np.ndarray, list[str], list[float]]:
    h, w = img_bgr.shape[:2]
    vis = img_bgr.copy()
    overlay = img_bgr.copy()
    label_lines: list[str] = []
    confs: list[float] = []

    boxes = result.boxes
    masks = result.masks
    n = 0 if boxes is None else len(boxes)

    if n > 0:
        conf_arr = boxes.conf.cpu().numpy()
        xyxy_arr = boxes.xyxy.cpu().numpy()
        polys_px = masks.xy if masks is not None else []
        polys_norm = masks.xyn if masks is not None else []

        # Sort top-to-bottom, left-to-right for stable coloring
        order = sorted(range(n), key=lambda i: (round(float(xyxy_arr[i][1]) / 40), float(xyxy_arr[i][0])))
        for rank, i in enumerate(order):
            c = float(conf_arr[i])
            confs.append(c)
            col = PALETTE_BGR[rank % len(PALETTE_BGR)]
            if i < len(polys_px) and len(polys_px[i]) >= 3:
                pts = np.round(polys_px[i]).astype(np.int32).reshape(-1, 1, 2)
                cv2.fillPoly(overlay, [pts], col)
                cv2.polylines(vis, [pts], isClosed=True, color=col, thickness=2, lineType=cv2.LINE_AA)
                pn = polys_norm[i].clip(0.0, 1.0)
                label_lines.append("0 " + " ".join(f"{v:.6f}" for v in pn.reshape(-1)))

        cv2.addWeighted(overlay, 0.35, vis, 0.65, 0.0, vis)

        # Draw crisp outlines & confidence labels on top after blending
        for rank, i in enumerate(order):
            c = float(conf_arr[i])
            col = PALETTE_BGR[rank % len(PALETTE_BGR)]
            if i < len(polys_px) and len(polys_px[i]) >= 3:
                pts = np.round(polys_px[i]).astype(np.int32).reshape(-1, 1, 2)
                cv2.polylines(vis, [pts], isClosed=True, color=col, thickness=2, lineType=cv2.LINE_AA)
            x1, y1, x2, y2 = [int(round(v)) for v in xyxy_arr[i]]
            cx, cy = max(4, min(w - 90, (x1 + x2) // 2 - 28)), max(26, min(h - 8, (y1 + y2) // 2))
            txt = f"#{rank + 1} {c:.2f}"
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
            cv2.rectangle(vis, (cx - 4, cy - th - 6), (cx + tw + 4, cy + 4), (15, 15, 15), -1)
            cv2.putText(vis, txt, (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.65, col, 2, cv2.LINE_AA)

    # Top banner
    cv2.rectangle(vis, (0, 0), (w, 34), (15, 15, 15), -1)
    banner = f"{title} | {w}x{h} | pred={n}" + (f" (min={min(confs):.2f}, max={max(confs):.2f})" if confs else " (EMPTY)")
    cv2.putText(vis, banner, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (100, 240, 255), 2, cv2.LINE_AA)
    return vis, label_lines, confs


def save_montages(vis_paths: list[Path], out_dir: Path, prefix: str, cols: int = 3, per_page: int = 12) -> list[Path]:
    saved: list[Path] = []
    if not vis_paths:
        return saved
    tw, th = 640, 480
    for pi in range(0, len(vis_paths), per_page):
        chunk = vis_paths[pi : pi + per_page]
        rows = (len(chunk) + cols - 1) // cols
        canvas = np.full((rows * th, cols * tw, 3), 18, dtype=np.uint8)
        for idx, vp in enumerate(chunk):
            im = cv2.imread(str(vp))
            if im is None:
                continue
            ih, iw = im.shape[:2]
            ratio = min(tw / iw, th / ih)
            nw, nh = int(round(iw * ratio)), int(round(ih * ratio))
            rs = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA)
            r, c = divmod(idx, cols)
            ox = c * tw + (tw - nw) // 2
            oy = r * th + (th - nh) // 2
            canvas[oy : oy + nh, ox : ox + nw] = rs
        out_p = out_dir / f"overview_{prefix}_p{pi // per_page + 1}.jpg"
        cv2.imwrite(str(out_p), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        saved.append(out_p)
    return saved


def write_gallery_html(out_root: Path, sections: list[tuple[str, list[dict]]]) -> None:
    blocks = []
    for sec_name, rows in sections:
        cards = []
        for r in rows:
            rel_vis = f"{sec_name}/vis/{r['safe_name']}"
            badge = "empty" if r["n_pred"] == 0 else "ok"
            cards.append(
                f"""
                <div class="card">
                  <div class="hdr">
                    <span class="badge {badge}">n={r['n_pred']}</span>
                    <span class="fn">{html.escape(r['file_name'])}</span>
                    <span class="meta">{r['size']} | confs: {r['confs']}</span>
                  </div>
                  <a href="{rel_vis}" target="_blank"><img src="{rel_vis}" loading="lazy"></a>
                </div>
                """
            )
        blocks.append(f"<h2>{html.escape(sec_name)} ({len(rows)} 张)</h2><div class='grid'>{''.join(cards)}</div>")

    page = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>Stage 1 Inference Preview</title>
<style>
  body {{ font-family: system-ui, sans-serif; background: #111; color: #eee; margin: 16px; }}
  h1 {{ font-size: 20px; margin: 0 0 12px 0; }}
  h2 {{ font-size: 16px; margin: 20px 0 10px 0; color: #79c0ff; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(460px, 1fr)); gap: 12px; }}
  .card {{ background: #1b1b1b; border: 1px solid #333; border-radius: 8px; overflow: hidden; }}
  .hdr {{ padding: 6px 10px; font-size: 12px; display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }}
  .badge {{ padding: 2px 6px; border-radius: 4px; font-weight: 600; }}
  .badge.ok {{ background: #2ea043; }}
  .badge.empty {{ background: #da3633; }}
  .fn {{ font-weight: 600; }}
  .meta {{ color: #aaa; }}
  img {{ width: 100%; display: block; }}
</style>
</head>
<body>
  <h1>Stage 1 `package` 模型推理可视化（点击任意图查看原图）</h1>
  {"".join(blocks)}
</body>
</html>
"""
    (out_root / "index.html").write_text(page, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--sources", nargs="+", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--imgsz", type=int, default=768)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.6)
    ap.add_argument("--device", default="0")
    args = ap.parse_args()

    ensure_local_font()
    model = YOLO(args.weights)
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    sections: list[tuple[str, list[dict]]] = []
    all_montages: list[Path] = []

    for src_str in args.sources:
        src_dir = Path(src_str)
        assert src_dir.is_dir(), f"Not found: {src_dir}"
        sec_name = src_dir.name
        sec_out = out_root / sec_name
        vis_dir = sec_out / "vis"
        lbl_dir = sec_out / "labels"
        vis_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        imgs = sorted(p for p in src_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS)
        rows: list[dict] = []
        vis_paths: list[Path] = []

        for img_p in imgs:
            im_bgr = cv2.imread(str(img_p))
            if im_bgr is None:
                continue
            h, w = im_bgr.shape[:2]
            res = model.predict(
                source=im_bgr,
                imgsz=args.imgsz,
                conf=args.conf,
                iou=args.iou,
                device=args.device,
                retina_masks=True,
                verbose=False,
            )[0]

            safe_name = img_p.name.replace(":", "-")
            vis, lbl_lines, confs = draw_predictions(im_bgr, res, f"{sec_name}/{img_p.name}")
            vp = vis_dir / safe_name
            cv2.imwrite(str(vp), vis, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            (lbl_dir / (Path(safe_name).stem + ".txt")).write_text("\n".join(lbl_lines), encoding="utf-8")
            vis_paths.append(vp)
            rows.append(
                {
                    "file_name": img_p.name,
                    "safe_name": safe_name,
                    "size": f"{w}x{h}",
                    "n_pred": len(confs),
                    "min_conf": f"{min(confs):.3f}" if confs else "",
                    "max_conf": f"{max(confs):.3f}" if confs else "",
                    "confs": ", ".join(f"{c:.2f}" for c in confs) if confs else "-",
                }
            )

        with (sec_out / "summary.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

        montages = save_montages(vis_paths, out_root, sec_name, cols=3, per_page=12)
        all_montages.extend(montages)
        sections.append((sec_name, rows))

        tot_pred = sum(r["n_pred"] for r in rows)
        n_empty = sum(1 for r in rows if r["n_pred"] == 0)
        print(f"[{sec_name}] imgs={len(rows)}, total_preds={tot_pred}, avg={tot_pred/max(1,len(rows)):.2f}/img, empty={n_empty}")
        for r in rows:
            print(f"  {r['file_name']:<46} {r['size']:<10} n={r['n_pred']:2d} confs=[{r['confs']}]")

    write_gallery_html(out_root, sections)
    print("\nMontages:", [str(p) for p in all_montages])
    print("HTML gallery:", out_root / "index.html")


if __name__ == "__main__":
    main()
