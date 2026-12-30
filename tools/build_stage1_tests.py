"""Build 5 clean, zero-leakage Stage 1 (`package` single-class YOLO-seg) test sets
from `/home/ml_data` under `data/stage1_tests/`:

  1. test1_2d_heldout_roi    : Held-out `val` images from all 12 accepted 2D sites (ROI-masked)
  2. test2_3d_heldout_roi    : Held-out `val` images from all 5 accepted 3D sites (ROI-masked)
  3. test3_3d_unseen_yysf    : Completely unseen 3D real site (`YY_SF_data`, all 385 val imgs)
  4. test4_sim_10scenarios   : 10-scenario stress-test benchmark (100/scenario = 1,000 imgs)
  5. test5_cp_maskrcnn_roi   : Curated 463-img CP benchmark (`463_test.json`, DJ_CP ROI-masked)

Every test set is strictly verified to have 0 filename overlap with Stage 1 training/val sets.

Usage:
  python3 tools/build_stage1_tests.py
"""
from __future__ import annotations

import csv
import json
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
ML_DATA = Path("/home/ml_data")
OUT_ROOT = ROOT / "data" / "stage1_tests"

GRAY = (114, 114, 114)
DROP_CATS = {"debris", "robot", "cage_plane", "cage", "unknown"}

# Exact ROI bounds matching `data/stage1_25x100_roi` (x0, y0, x1, y1; None means full edge)
ROI_2D: dict[str, tuple[int, int, int | None, int | None] | None] = {
    "2026-11-07-sf-baoshan": (230, 0, None, None),
    "2026-11-19-sf-anqing": (210, 0, None, None),
    "2026-11-19-sf-baoshan": (200, 0, None, None),
    "2026-11-19-sf-changshu": (200, 0, 1323, None),
    "2026-11-19-sf-changxing": None,
    "2026-11-19-sf-huaxin": (180, 0, None, None),
    "2026-11-19-sf-shunhang": (160, 0, 1253, None),
    "2026-12-21-xiaohe-hantang": None,
    "HXYTA_part_20251209-20260305_1991": None,
    "YYSF_part_20260114-20260302_2943": None,
    "jiaxing_2D": (5, 0, None, None),
    "jiaxing_2D_s2": None,
}

TAG_2D: dict[str, str] = {
    "2026-11-07-sf-baoshan": "2d-1107-sf-baoshan",
    "2026-11-19-sf-anqing": "2d-1119-sf-anqing",
    "2026-11-19-sf-baoshan": "2d-1119-sf-baoshan",
    "2026-11-19-sf-changshu": "2d-1119-sf-changshu",
    "2026-11-19-sf-changxing": "2d-1119-sf-changxing",
    "2026-11-19-sf-huaxin": "2d-1119-sf-huaxin",
    "2026-11-19-sf-shunhang": "2d-1119-sf-shunhang",
    "2026-12-21-xiaohe-hantang": "2d-1221-xiaohe-hantang",
    "HXYTA_part_20251209-20260305_1991": "2d-hxyta-1991",
    "YYSF_part_20260114-20260302_2943": "2d-yysf-2943",
    "jiaxing_2D": "2d-jiaxing-s1",
    "jiaxing_2D_s2": "2d-jiaxing-s2",
}

SPECS_3D_HELDOUT: list[tuple[str, str, int, tuple[int, int, int | None, int | None] | None]] = [
    ("2026-11-04-HX_SF_STATIC_508", "3d-hxsf-static508", 100, None),
    ("DJ_CP_data/20250604-20250901_12300", "3d-djcp-12300", 50, (230, 180, None, None)),
    ("DJ_CP_data/20250909-20251029_9037", "3d-djcp-9037", 50, (230, 180, None, None)),
    ("HX_YTA_data/HX_YTA_20251127-20260307_9590", "3d-hxyta-9590", 25, None),
    ("HX_YTA_data/HX_YTA_20251204-20260421_8402_NC", "3d-hxyta-8402nc", 25, (256, 0, 1232, None)),
    ("HX_YTA_data/HX_YTA_20260228-20260323_4542", "3d-hxyta-4542", 25, None),
    ("HX_YTA_data/HX_YTA_20260307-20260325_8401", "3d-hxyta-8401", 25, None),
    ("JX_YTA_data/JX_YTA_20251026-20251028_2401", "3d-jxyta-2401", 100, (340, 0, 1342, None)),
    ("LAB_data/LAB_20251110_611", "3d-lab-611", 100, (320, 0, 1103, None)),
]

SIM_SCENARIOS: list[tuple[str, str, str]] = [
    ("1.less_bag", "sim-01-less-bag", "less_bag_val.json"),
    ("2.more_bag", "sim-02-more-bag", "more_bag_val.json"),
    ("3.less_box", "sim-03-less-box", "less_box_val.json"),
    ("4.more_box", "sim-04-more-box", "more_box_val.json"),
    ("5.less_mix", "sim-05-less-mix", "less_mix_val.json"),
    ("6.more_mix", "sim-06-more-mix", "more_mix_val.json"),
    ("7.small_bag", "sim-07-small-bag", "small_bag_val.json"),
    ("8.wrinkled_bag", "sim-08-wrinkled-bag", "wrinkled_bag_val.json"),
    ("9.black_bag", "sim-09-black-bag", "black_bag_val.json"),
    ("10.NC", "sim-10-nc", "NC_val.json"),
]


def norm_orig(fname: str) -> str:
    s = Path(fname).name
    m = re.search(r"(check_color_img_.*|color_img_.*|img_.*|\d{4}-\d{2}-\d{2}.*)", s)
    if m:
        s = m.group(1)
    elif "_" in s:
        s = s.split("_", 1)[1]
    return re.sub(r"[-_:]", "", s).lower()


def collect_forbidden_norms() -> set[str]:
    norms: set[str] = set()
    for d in [
        ROOT / "data" / "stage1_accepted_merged_roi",
        ROOT / "data" / "stage1_5src_cvat_roi",
        ROOT / "data" / "stage1_25x100_roi",
    ]:
        if d.exists():
            for p in (d / "images").rglob("*.jpg"):
                norms.add(norm_orig(p.name))
    return norms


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
    clip_edges = [
        (x0, y0, x1, y0),
        (x1, y0, x1, y1),
        (x1, y1, x0, y1),
        (x0, y1, x0, y0),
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


def evenly_pick(items: list[Any], k: int) -> list[Any]:
    if len(items) <= k:
        return list(items)
    idxs = np.linspace(0, len(items) - 1, k, dtype=int)
    seen = set()
    out = []
    for i in idxs:
        ii = int(i)
        if ii not in seen:
            seen.add(ii)
            out.append(items[ii])
    return out


def init_test_dir(out_dir: Path) -> None:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "images" / "test").mkdir(parents=True, exist_ok=True)
    (out_dir / "labels" / "test").mkdir(parents=True, exist_ok=True)


def write_test_yaml(out_dir: Path) -> None:
    text = (
        f"path: {out_dir.resolve().as_posix()}\n"
        "train: images/test\n"
        "val: images/test\n"
        "test: images/test\n"
        "nc: 1\n"
        "names:\n"
        "  0: package\n"
    )
    (out_dir / "data.yaml").write_text(text, encoding="utf-8")


def apply_roi_and_save(
    src_img: Path,
    dst_img: Path,
    polys_px: list[list[tuple[float, float]]],
    roi: tuple[int, int, int | None, int | None] | None,
) -> tuple[int, int, list[list[tuple[float, float]]], int, int]:
    with Image.open(src_img) as pil:
        rgb = pil.convert("RGB")
        w, h = rgb.size
        kept: list[list[tuple[float, float]]] = []
        clipped_cnt = 0
        dropped_cnt = 0

        if roi is not None:
            x0, y0, x1_raw, y1_raw = roi
            x1 = w if x1_raw is None else min(w, x1_raw)
            y1 = h if y1_raw is None else min(h, y1_raw)
            draw = ImageDraw.Draw(rgb)
            if x0 > 0:
                draw.rectangle((0, 0, x0, h), fill=GRAY)
            if x1 < w:
                draw.rectangle((x1, 0, w, h), fill=GRAY)
            if y0 > 0:
                draw.rectangle((0, 0, w, y0), fill=GRAY)
            if y1 < h:
                draw.rectangle((0, y1, w, h), fill=GRAY)

            for pts in polys_px:
                pts_c = [(min(float(w), max(0.0, x)), min(float(h), max(0.0, y))) for x, y in pts]
                oa = poly_area(pts_c)
                if oa < 16.0:
                    dropped_cnt += 1
                    continue
                cl = clip_polygon_rect(pts_c, float(x0), float(y0), float(x1), float(y1))
                na = poly_area(cl)
                if not cl or na / oa < 0.4 or na < 16.0:
                    dropped_cnt += 1
                    continue
                if na < oa * 0.995:
                    clipped_cnt += 1
                kept.append(cl)
            rgb.save(dst_img, quality=95)
        else:
            shutil.copy2(src_img, dst_img)
            for pts in polys_px:
                pts_c = [(min(float(w), max(0.0, x)), min(float(h), max(0.0, y))) for x, y in pts]
                if poly_area(pts_c) < 16.0:
                    dropped_cnt += 1
                    continue
                kept.append(pts_c)
    return w, h, kept, clipped_cnt, dropped_cnt


def write_yolo_label(dst_lbl: Path, polys_px: list[list[tuple[float, float]]], w: int, h: int) -> None:
    lines = []
    for pts in polys_px:
        coords = " ".join(f"{x / w:.6f} {y / h:.6f}" for x, y in pts)
        lines.append(f"0 {coords}")
    dst_lbl.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def save_preview_grid(test_dir: Path, preview_path: Path, title: str, max_n: int = 6) -> None:
    imgs = sorted((test_dir / "images" / "test").glob("*.jpg"))
    picked = evenly_pick(imgs, max_n)
    tiles = []
    for p in picked:
        im = cv2.imread(str(p))
        if im is None:
            continue
        h, w = im.shape[:2]
        lp = test_dir / "labels" / "test" / f"{p.stem}.txt"
        ov = im.copy()
        n = 0
        if lp.is_file():
            for idx, ln in enumerate(lp.read_text(encoding="utf-8").splitlines()):
                parts = ln.strip().split()
                if len(parts) >= 7:
                    pts = np.array(list(map(float, parts[1:])), dtype=np.float32).reshape(-1, 2)
                    pts[:, 0] *= w
                    pts[:, 1] *= h
                    pts_i = np.round(pts).astype(np.int32).reshape(-1, 1, 2)
                    col = [(60, 230, 60), (255, 160, 40), (60, 210, 255), (220, 80, 240), (80, 120, 255)][idx % 5]
                    cv2.fillPoly(ov, [pts_i], col)
                    cv2.polylines(im, [pts_i], True, col, 2)
                    n += 1
        cv2.addWeighted(ov, 0.35, im, 0.65, 0, im)
        cv2.putText(im, f"{p.stem[:32]} n={n}", (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (0, 255, 255), 2)
        tiles.append(cv2.resize(im, (640, 480)))
    if tiles:
        while len(tiles) < 6:
            tiles.append(np.zeros((480, 640, 3), dtype=np.uint8))
        grid = np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:6])])
        preview_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(preview_path), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 85])


def extract_coco_polys(
    coco_json: Path,
    img_dir: Path,
    valid_names: set[str] | None = None,
) -> list[tuple[Path, list[list[tuple[float, float]]], int, bool]]:
    d = json.loads(coco_json.read_text(encoding="utf-8"))
    cats = {c["id"]: c["name"] for c in d["categories"]}
    anns_by_img: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for a in d["annotations"]:
        anns_by_img[int(a["image_id"])].append(a)

    img_lookup = {p.name: p for p in img_dir.glob("*") if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}}
    records = []
    for im in d["images"]:
        fn = Path(im["file_name"]).name
        p = img_lookup.get(fn) or img_lookup.get(fn.replace(":", "-"))
        if p is None:
            continue
        if valid_names is not None and p.name not in valid_names:
            continue
        with Image.open(p) as pil:
            aw, ah = pil.size
        jw, jh = int(im["width"]), int(im["height"])
        rescaled = (aw, ah) != (jw, jh)
        sx = aw / jw if rescaled else 1.0
        sy = ah / jh if rescaled else 1.0

        polys_px: list[list[tuple[float, float]]] = []
        n_drop_cat = 0
        for a in anns_by_img.get(int(im["id"]), []):
            cname = cats.get(a["category_id"], "").strip().lower()
            if cname in DROP_CATS:
                n_drop_cat += 1
                continue
            seg = a.get("segmentation", [])
            if not isinstance(seg, list):
                continue
            cand = []
            for raw in seg:
                if isinstance(raw, list) and len(raw) >= 6:
                    pts = [(float(raw[i]) * sx, float(raw[i + 1]) * sy) for i in range(0, len(raw) - 1, 2)]
                    if poly_area(pts) >= 16.0:
                        cand.append(pts)
            if cand:
                polys_px.append(max(cand, key=poly_area))
        records.append((p, polys_px, n_drop_cat, rescaled))
    records.sort(key=lambda r: r[0].name)
    return records


def finalize_test_set(
    name: str,
    desc: str,
    out_dir: Path,
    rows: list[dict[str, Any]],
    forbidden: set[str],
    preview_dir: Path,
) -> dict[str, Any]:
    # Strict zero-leakage assertion
    test_norms = {norm_orig(r["out_image"]) for r in rows}
    leak = test_norms & forbidden
    assert not leak, f"[{name}] LEAKAGE DETECTED: {len(leak)} images overlap with Stage 1 train/val!"

    write_test_yaml(out_dir)
    with (out_dir / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    by_src_imgs: Counter[str] = Counter()
    by_src_inst: Counter[str] = Counter()
    by_src_empty: Counter[str] = Counter()
    for r in rows:
        s = r["source"]
        by_src_imgs[s] += 1
        by_src_inst[s] += int(r["n_instances"])
        if int(r["n_instances"]) == 0:
            by_src_empty[s] += 1

    lines = [
        f"# Stage 1 Test Set: `{name}`",
        "",
        f"- Description: {desc}",
        f"- Total images: **{len(rows)}** (empty: **{sum(by_src_empty.values())}**)",
        f"- Total `package` instances: **{sum(by_src_inst.values())}** (avg **{sum(by_src_inst.values())/max(1,len(rows)):.2f}**/img)",
        f"- Train/val overlap check: **0** (verified)",
        "",
        "| source | images | instances | avg/img | empty |",
        "|---|---:|---:|---:|---:|",
    ]
    for s in sorted(by_src_imgs):
        ni, na, ne = by_src_imgs[s], by_src_inst[s], by_src_empty[s]
        lines.append(f"| `{s}` | {ni} | {na} | {na/max(1,ni):.2f} | {ne} |")
    lines.append(f"| **TOTAL** | **{len(rows)}** | **{sum(by_src_inst.values())}** | **{sum(by_src_inst.values())/max(1,len(rows)):.2f}** | **{sum(by_src_empty.values())}** |")
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    save_preview_grid(out_dir, preview_dir / f"{name}_preview.jpg", name)
    print(f"[BUILT] {name:<26} | imgs={len(rows):4d} | insts={sum(by_src_inst.values()):5d} | avg={sum(by_src_inst.values())/max(1,len(rows)):5.2f} | overlap=0")
    return {
        "name": name,
        "desc": desc,
        "imgs": len(rows),
        "insts": sum(by_src_inst.values()),
        "empty": sum(by_src_empty.values()),
        "sources": len(by_src_imgs),
    }


def build_test1_2d_heldout(forbidden: set[str], preview_dir: Path) -> dict[str, Any]:
    name = "test1_2d_heldout_roi"
    out_dir = OUT_ROOT / name
    init_test_dir(out_dir)
    rows: list[dict[str, Any]] = []

    for ds, roi in ROI_2D.items():
        tag = TAG_2D[ds]
        img_dir = ML_DATA / "2D_train_data" / ds / "images" / "val"
        lbl_dir = ML_DATA / "2D_train_data" / ds / "labels" / "val"
        cands = [p for p in sorted(img_dir.glob("*.jpg")) if norm_orig(p.name) not in forbidden]
        picked = evenly_pick(cands, 50)
        for p in picked:
            with Image.open(p) as pil:
                w0, h0 = pil.size
            lp = lbl_dir / f"{p.stem}.txt"
            polys_px: list[list[tuple[float, float]]] = []
            if lp.is_file():
                for ln in lp.read_text(encoding="utf-8").splitlines():
                    parts = ln.strip().split()
                    if len(parts) < 7:
                        continue
                    coords = list(map(float, parts[1:]))
                    if len(coords) % 2 == 1:
                        coords = coords[1:]
                    pts = [(coords[i] * w0, coords[i + 1] * h0) for i in range(0, len(coords) - 1, 2)]
                    if len(pts) >= 3:
                        polys_px.append(pts)
            safe_stem = p.stem.replace(":", "-")
            out_name = f"{tag}_{safe_stem}.jpg"
            dst_img = out_dir / "images" / "test" / out_name
            dst_lbl = out_dir / "labels" / "test" / f"{tag}_{safe_stem}.txt"
            w, h, kept, clp, drp = apply_roi_and_save(p, dst_img, polys_px, roi)
            write_yolo_label(dst_lbl, kept, w, h)
            rows.append({
                "source": tag,
                "orig_dataset": ds,
                "out_image": f"images/test/{out_name}",
                "orig_path": str(p),
                "width": w,
                "height": h,
                "roi_masked": int(roi is not None),
                "n_instances": len(kept),
                "n_clipped": clp,
                "n_dropped": drp,
            })

    return finalize_test_set(
        name,
        "Held-out `val` images (up to 50/site, 0% train overlap, ROI-masked) across all 12 accepted 2D real sites.",
        out_dir,
        rows,
        forbidden,
        preview_dir,
    )


def build_test2_3d_heldout(forbidden: set[str], preview_dir: Path) -> dict[str, Any]:
    name = "test2_3d_heldout_roi"
    out_dir = OUT_ROOT / name
    init_test_dir(out_dir)
    rows: list[dict[str, Any]] = []

    for rel, tag, cap, roi in SPECS_3D_HELDOUT:
        d = ML_DATA / "3D_train_data" / rel
        img_dir = d / "images" / "val"
        coco_json = sorted((d / "annotations").glob("*_train.json"))[0]
        valid = {p.name for p in img_dir.glob("*.jpg") if norm_orig(p.name) not in forbidden}
        recs = extract_coco_polys(coco_json, img_dir, valid_names=valid)
        picked = evenly_pick(recs, cap)
        for p, polys_px, n_drop_cat, rescaled in picked:
            safe_stem = p.stem.replace(":", "-")
            out_name = f"{tag}_{safe_stem}.jpg"
            dst_img = out_dir / "images" / "test" / out_name
            dst_lbl = out_dir / "labels" / "test" / f"{tag}_{safe_stem}.txt"
            w, h, kept, clp, drp = apply_roi_and_save(p, dst_img, polys_px, roi)
            write_yolo_label(dst_lbl, kept, w, h)
            rows.append({
                "source": tag,
                "orig_dataset": rel,
                "out_image": f"images/test/{out_name}",
                "orig_path": str(p),
                "width": w,
                "height": h,
                "roi_masked": int(roi is not None),
                "rescaled": int(rescaled),
                "n_drop_cat": n_drop_cat,
                "n_instances": len(kept),
                "n_clipped": clp,
                "n_dropped": drp,
            })

    return finalize_test_set(
        name,
        "Held-out `val` images (0% train overlap, ROI-masked) across all 5 accepted 3D real sites (9 sub-datasets).",
        out_dir,
        rows,
        forbidden,
        preview_dir,
    )


def build_test3_3d_unseen_yysf(forbidden: set[str], preview_dir: Path) -> dict[str, Any]:
    name = "test3_3d_unseen_yysf"
    out_dir = OUT_ROOT / name
    init_test_dir(out_dir)
    rows: list[dict[str, Any]] = []

    specs = [
        ("YY_SF_data/YY_SF_20260117-20260304_3691", "yysf-3691"),
        ("YY_SF_data/YY_SF_20260421-20260427_185", "yysf-185"),
    ]
    for rel, tag in specs:
        d = ML_DATA / "3D_train_data" / rel
        img_dir = d / "images" / "val"
        coco_json = sorted((d / "annotations").glob("*_train.json"))[0]
        valid = {p.name for p in img_dir.glob("*.jpg") if norm_orig(p.name) not in forbidden}
        recs = extract_coco_polys(coco_json, img_dir, valid_names=valid)
        for p, polys_px, n_drop_cat, rescaled in recs:
            safe_stem = p.stem.replace(":", "-")
            out_name = f"{tag}_{safe_stem}.jpg"
            dst_img = out_dir / "images" / "test" / out_name
            dst_lbl = out_dir / "labels" / "test" / f"{tag}_{safe_stem}.txt"
            w, h, kept, clp, drp = apply_roi_and_save(p, dst_img, polys_px, roi=None)
            write_yolo_label(dst_lbl, kept, w, h)
            rows.append({
                "source": tag,
                "orig_dataset": rel,
                "out_image": f"images/test/{out_name}",
                "orig_path": str(p),
                "width": w,
                "height": h,
                "roi_masked": 0,
                "rescaled": int(rescaled),
                "n_drop_cat": n_drop_cat,
                "n_instances": len(kept),
                "n_clipped": clp,
                "n_dropped": drp,
            })

    return finalize_test_set(
        name,
        "Completely UNSEEN real 3D warehouse site (`YY_SF_data`: all 385 val images, raw unmasked 1536x1280).",
        out_dir,
        rows,
        forbidden,
        preview_dir,
    )


def build_test4_sim_10scenarios(forbidden: set[str], preview_dir: Path) -> dict[str, Any]:
    name = "test4_sim_10scenarios"
    out_dir = OUT_ROOT / name
    init_test_dir(out_dir)
    rows: list[dict[str, Any]] = []

    for sub, tag, jname in SIM_SCENARIOS:
        d = ML_DATA / "SimulationTestImages" / sub
        img_dir = d / "images"
        coco_json = d / "annotations" / jname
        recs = extract_coco_polys(coco_json, img_dir)
        recs = [r for r in recs if norm_orig(r[0].name) not in forbidden]
        picked = evenly_pick(recs, 100)
        for p, polys_px, n_drop_cat, rescaled in picked:
            safe_stem = p.stem.replace(":", "-")
            out_name = f"{tag}_{safe_stem}.jpg"
            dst_img = out_dir / "images" / "test" / out_name
            dst_lbl = out_dir / "labels" / "test" / f"{tag}_{safe_stem}.txt"
            w, h, kept, clp, drp = apply_roi_and_save(p, dst_img, polys_px, roi=None)
            write_yolo_label(dst_lbl, kept, w, h)
            rows.append({
                "source": tag,
                "orig_dataset": sub,
                "out_image": f"images/test/{out_name}",
                "orig_path": str(p),
                "width": w,
                "height": h,
                "roi_masked": 0,
                "rescaled": int(rescaled),
                "n_drop_cat": n_drop_cat,
                "n_instances": len(kept),
                "n_clipped": clp,
                "n_dropped": drp,
            })

    return finalize_test_set(
        name,
        "10-scenario stress-test benchmark from `SimulationTestImages` (100/scenario = 1,000 imgs, raw 1536x1280).",
        out_dir,
        rows,
        forbidden,
        preview_dir,
    )


def build_test5_cp_maskrcnn_roi(forbidden: set[str], preview_dir: Path) -> dict[str, Any]:
    name = "test5_cp_maskrcnn_roi"
    out_dir = OUT_ROOT / name
    init_test_dir(out_dir)
    rows: list[dict[str, Any]] = []

    d = ML_DATA / "MaskRcnn_Test_Data"
    recs = extract_coco_polys(d / "annotations" / "463_test.json", d / "images")
    recs = [r for r in recs if norm_orig(r[0].name) not in forbidden]
    roi = (230, 180, None, None)

    for p, polys_px, n_drop_cat, rescaled in recs:
        safe_stem = p.stem.replace(":", "-")
        out_name = f"cp463_{safe_stem}.jpg"
        dst_img = out_dir / "images" / "test" / out_name
        dst_lbl = out_dir / "labels" / "test" / f"cp463_{safe_stem}.txt"
        w, h, kept, clp, drp = apply_roi_and_save(p, dst_img, polys_px, roi=roi)
        write_yolo_label(dst_lbl, kept, w, h)
        rows.append({
            "source": "cp463",
            "orig_dataset": "MaskRcnn_Test_Data/463_test.json",
            "out_image": f"images/test/{out_name}",
            "orig_path": str(p),
            "width": w,
            "height": h,
            "roi_masked": 1,
            "rescaled": int(rescaled),
            "n_drop_cat": n_drop_cat,
            "n_instances": len(kept),
            "n_clipped": clp,
            "n_dropped": drp,
        })

    return finalize_test_set(
        name,
        "Curated 463-image CP MaskRCNN benchmark (`463_test.json`, ROBOT/UNKNOWN dropped, DJ_CP ROI x>=230, y>=180).",
        out_dir,
        rows,
        forbidden,
        preview_dir,
    )


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    preview_dir = ROOT / "data" / "stage1_tests" / "_previews"
    forbidden = collect_forbidden_norms()
    print(f"Loaded {len(forbidden)} forbidden (train/val) normalized filenames for strict zero-leakage check.")

    summaries = [
        build_test1_2d_heldout(forbidden, preview_dir),
        build_test2_3d_heldout(forbidden, preview_dir),
        build_test3_3d_unseen_yysf(forbidden, preview_dir),
        build_test4_sim_10scenarios(forbidden, preview_dir),
        build_test5_cp_maskrcnn_roi(forbidden, preview_dir),
    ]

    lines = [
        "# Stage 1 Test Suite Summary (`data/stage1_tests`)",
        "",
        "All 5 test sets are built from `/home/ml_data` in single-class `package` YOLO-seg format and verified to have **0 image overlap** with Stage 1 training/val datasets.",
        "",
        "| Test Set | Images | Instances | Avg/Img | Empty | Sub-sources | Description |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    tot_i = tot_a = tot_e = 0
    for s in summaries:
        tot_i += s["imgs"]
        tot_a += s["insts"]
        tot_e += s["empty"]
        lines.append(
            f"| `{s['name']}` | {s['imgs']} | {s['insts']} | {s['insts']/max(1,s['imgs']):.2f} | {s['empty']} | {s['sources']} | {s['desc']} |"
        )
    lines.append(f"| **TOTAL** | **{tot_i}** | **{tot_a}** | **{tot_a/max(1,tot_i):.2f}** | **{tot_e}** | — | 5 Stage 1 evaluation benchmarks |")
    (OUT_ROOT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
