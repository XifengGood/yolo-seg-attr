"""Build Stage 1 single-class (`0: package`) ROI-masked YOLO-seg dataset from the
5 curated datasets under /home/oddeye/data/AI-Dataset:
  - 2d-1105-1107-1108-601 (bs, 601 imgs, 1440x1080) -> mask x < 230
  - 2d-anqing-402         (aq, 402 imgs, 1440x1080) -> mask x < 210 (+ right x >= 1240 when right-exposed)
  - 2d-changxing-785      (cx, 785 imgs, 1440x1080) -> untouched
  - 3d-to-2d-545          (d3, 542 imgs, 1536x1280) -> mask x >= 1200
  - nc-91                 (nc,  91 imgs, 1536x1280) -> mask x >= 1200

Uses time-block stratified 80/20 train/val split per source (gap > 30s or max 40 frames)
and exact Sutherland-Hodgman convex polygon clipping. Reads labels directly from
`labels/train/*.txt` so any manual edits (e.g. via tools/label/editor.py) are preserved.

Usage:
  python3 tools/build_stage1_5src_roi.py
"""
from __future__ import annotations

import argparse
import datetime as dt
import random
import re
import shutil
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
FILL = (114, 114, 114)
TS_RE = re.compile(r"(\d{4})-(\d{2})-(\d{2})_(\d{2})[-_](\d{2})[-_](\d{2})\.(\d{3})")

SOURCES = [
    ("2d-1105-1107-1108-601", "bs"),
    ("2d-anqing-402", "aq"),
    ("2d-changxing-785", "cx"),
    ("3d-to-2d-545", "d3"),
    ("nc-91", "nc"),
]


def parse_ts(name: str, fallback: float) -> float:
    m = TS_RE.search(name)
    if not m:
        return fallback
    g = list(map(int, m.groups()))
    return dt.datetime(*g[:6], g[6] * 1000).timestamp()


def rect_poly(x0: float, y0: float, x1: float, y1: float) -> list[tuple[float, float]]:
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def is_aq_right_exposed(img: Image.Image) -> bool:
    crop = img.crop((1110, 0, 1190, img.height)).resize((40, 100), Image.BILINEAR)
    px = list(crop.getdata())
    return (sum(r - b for r, _, b in px) / max(1, len(px))) > 40.0


def poly_area(pts: list[tuple[float, float]]) -> float:
    n = len(pts)
    if n < 3:
        return 0.0
    s = 0.0
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        s += x1 * y2 - x2 * y1
    return 0.5 * abs(s)


def clip_polygon_rect(
    pts: list[tuple[float, float]], x0: float, y0: float, x1: float, y1: float
) -> list[tuple[float, float]]:
    """Exact Sutherland-Hodgman clipping of polygon against axis-aligned rect [x0, x1] x [y0, y1]."""
    clip_edges = [
        (x0, y0, x1, y0),  # top
        (x1, y0, x1, y1),  # right
        (x1, y1, x0, y1),  # bottom
        (x0, y1, x0, y0),  # left
    ]
    out = list(pts)
    for ax, ay, bx, by in clip_edges:
        if not out:
            return []
        ex, ey = bx - ax, by - ay

        def inside(p: tuple[float, float]) -> bool:
            return ex * (p[1] - ay) - ey * (p[0] - ax) >= -1e-9

        def intersect(p1: tuple[float, float], p2: tuple[float, float]) -> tuple[float, float]:
            dx, dy = p2[0] - p1[0], p2[1] - p1[1]
            denom = ex * dy - ey * dx
            if abs(denom) < 1e-12:
                return p2
            t = max(0.0, min(1.0, (ex * (ay - p1[1]) - ey * (ax - p1[0])) / denom))
            return (p1[0] + t * dx, p1[1] + t * dy)

        inp = out
        out = []
        s = inp[-1]
        s_in = inside(s)
        for e in inp:
            e_in = inside(e)
            if e_in:
                if not s_in:
                    out.append(intersect(s, e))
                out.append(e)
            elif s_in:
                out.append(intersect(s, e))
            s, s_in = e, e_in

    cleaned: list[tuple[float, float]] = []
    for p in out:
        if not cleaned or abs(p[0] - cleaned[-1][0]) > 1e-4 or abs(p[1] - cleaned[-1][1]) > 1e-4:
            cleaned.append(p)
    if len(cleaned) >= 2 and abs(cleaned[0][0] - cleaned[-1][0]) <= 1e-4 and abs(cleaned[0][1] - cleaned[-1][1]) <= 1e-4:
        cleaned.pop()
    return cleaned if len(cleaned) >= 3 else []


def split_time_blocks(items: list[tuple[Path, Path, float]], val_ratio: float, seed: int) -> set[Path]:
    items = sorted(items, key=lambda x: x[2])
    blocks: list[list[Path]] = []
    cur: list[Path] = []
    last_ts = None
    for im_p, _, ts in items:
        if cur and (ts - last_ts > 30.0 or len(cur) >= 40):
            blocks.append(cur)
            cur = []
        cur.append(im_p)
        last_ts = ts
    if cur:
        blocks.append(cur)

    rng = random.Random(seed)
    target = int(round(len(items) * val_ratio))
    best_val: set[Path] = set()
    best_err = 10**9
    for _ in range(500):
        order = list(range(len(blocks)))
        rng.shuffle(order)
        got = 0
        cand: set[Path] = set()
        for idx in order:
            b = blocks[idx]
            if got >= target and abs(got + len(b) - target) > abs(got - target):
                break
            cand.update(b)
            got += len(b)
        err = abs(got - target)
        if err < best_err:
            best_err = err
            best_val = cand
            if err == 0:
                break
    return best_val


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-root", default="/home/oddeye/data/AI-Dataset")
    ap.add_argument("--out-dir", default=str(ROOT / "data" / "stage1_5src_roi"))
    ap.add_argument("--val-ratio", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    src_root = Path(args.src_root)
    out_dir = Path(args.out_dir)
    for sub in ("images", "labels"):
        for sp in ("train", "val"):
            dd = out_dir / sub / sp
            if dd.exists():
                shutil.rmtree(dd)
            dd.mkdir(parents=True, exist_ok=True)

    stats = []
    for ds_name, tag in SOURCES:
        ds_dir = src_root / ds_name
        img_dir = ds_dir / "images" / "Train" if (ds_dir / "images" / "Train").is_dir() else ds_dir / "images" / "train"
        lbl_dir = ds_dir / "labels" / "train"
        pairs = []
        for i, im_p in enumerate(sorted(img_dir.glob("*.jpg"))):
            lp = lbl_dir / (im_p.stem + ".txt")
            assert lp.exists(), f"Missing label: {lp}"
            pairs.append((im_p, lp, parse_ts(im_p.name, float(i))))

        val_set = split_time_blocks(pairs, args.val_ratio, args.seed)
        cnt = Counter()

        for im_p, lp, _ in pairs:
            sp = "val" if im_p in val_set else "train"
            safe_stem = im_p.stem.replace(":", "-")
            out_stem = f"{tag}_{safe_stem}"
            dst_img = out_dir / "images" / sp / f"{out_stem}.jpg"
            dst_lbl = out_dir / "labels" / sp / f"{out_stem}.txt"

            with Image.open(im_p) as im_rgb:
                im_rgb = im_rgb.convert("RGB")
                w, h = im_rgb.size
                roi_rect = None
                if tag in ("d3", "nc"):
                    roi_rect = (0.0, 0.0, 1200.0, float(h))
                elif tag == "bs":
                    roi_rect = (230.0, 0.0, float(w), float(h))
                elif tag == "aq":
                    xmax = 1240.0 if is_aq_right_exposed(im_rgb) else float(w)
                    roi_rect = (210.0, 0.0, xmax, float(h))

                if roi_rect is not None:
                    mask = Image.new("L", (w, h), 0)
                    ImageDraw.Draw(mask).polygon(rect_poly(*roi_rect), fill=255)
                    bg = Image.new("RGB", (w, h), FILL)
                    Image.composite(im_rgb, bg, mask).save(dst_img, quality=95)
                    cnt["masked"] += 1
                else:
                    shutil.copy2(im_p, dst_img)
                    cnt["kept"] += 1

            raw_lines = [ln.strip() for ln in lp.read_text(encoding="utf-8").splitlines() if ln.strip()]
            out_lines: list[str] = []
            for ln in raw_lines:
                vals = [float(v) for v in ln.split()[1:]]
                pts = [(vals[j] * w, vals[j + 1] * h) for j in range(0, len(vals) - 1, 2)]
                orig_a = poly_area(pts)
                if orig_a < 1.0:
                    cnt["dropped"] += 1
                    continue
                if roi_rect is not None:
                    pts = clip_polygon_rect(pts, *roi_rect)
                    new_a = poly_area(pts)
                    if not pts or new_a / orig_a < 0.4 or new_a < 16.0:
                        cnt["dropped"] += 1
                        continue
                    if new_a / orig_a < 0.995:
                        cnt["clipped"] += 1
                norm_str = " ".join(
                    f"{min(1.0, max(0.0, x / w)):.6f} {min(1.0, max(0.0, y / h)):.6f}" for x, y in pts
                )
                out_lines.append(f"0 {norm_str}")

            dst_lbl.write_text("\n".join(out_lines), encoding="utf-8")
            cnt[f"{sp}_img"] += 1
            cnt[f"{sp}_inst"] += len(out_lines)
            if not out_lines:
                cnt["empty"] += 1

        stats.append((ds_name, tag, cnt))
        print(
            f"[{tag}] {ds_name:<24} tr={cnt['train_img']:3d} va={cnt['val_img']:3d} "
            f"tr_inst={cnt['train_inst']:4d} va_inst={cnt['val_inst']:4d} "
            f"masked={cnt['masked']:3d} clipped={cnt['clipped']:3d} dropped={cnt['dropped']:2d} empty={cnt['empty']:2d}"
        )

    yaml_text = (
        "# Stage 1 single-class package segmentation (5 curated datasets, ROI-masked)\n"
        f"path: {out_dir.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "nc: 1\n"
        "names:\n"
        "  0: package\n"
    )
    (out_dir / "data.yaml").write_text(yaml_text, encoding="utf-8")

    tot_tr = sum(c["train_img"] for _, _, c in stats)
    tot_va = sum(c["val_img"] for _, _, c in stats)
    tot_ti = sum(c["train_inst"] for _, _, c in stats)
    tot_vi = sum(c["val_inst"] for _, _, c in stats)
    print(f"\nTOTAL: train={tot_tr} ({tot_ti} inst), val={tot_va} ({tot_vi} inst), total={tot_tr + tot_va} ({tot_ti + tot_vi} inst)")


if __name__ == "__main__":
    main()
