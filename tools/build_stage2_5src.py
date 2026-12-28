"""Build Stage 2 RGBM multi-task attribute dataset (`manifest.jsonl`) from the 5
curated datasets under `/home/oddeye/data/AI-Dataset`, aligned 1:1 with the
ROI-masked images and train/val split of `data/stage1_5src_roi`.

Maps legacy COCO categories & attributes into the canonical Stage 2 V2 schema
(matching `docs/annotation_spec.md` & `tools/cvat_io.py`):
  - box        -> package_type=box,  material_type=cardboard
  - bubble_box -> package_type=box,  material_type=foam
  - box_in_bag -> package_type=box,  material_type=plastic
  - mail       -> package_type=mail, material_type=paper
  - bag        -> package_type=bag,  material_type=plastic
  - bubble_bag -> package_type=bag,  material_type=bubble
  - roll=true  -> overrides package_type=cylindrical
  - broken=true -> damage=true

Outputs under `data/stage2_5src/`:
  - manifest.jsonl     (consumed directly by `train_stage2.py --manifest ...`)
  - split_summary.md   (per-source & per-attribute train/val breakdown + caveats)

Usage:
  python3 tools/build_stage2_5src.py
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]

PACKAGE_TYPES = ("box", "bag", "mail", "cylindrical", "irregular")
MATERIAL_TYPES = ("paper", "cardboard", "plastic", "bubble", "foam", "vacuum", "other")
BINARY_ATTRS = ("damage",)

SOURCES = [
    ("2d-1105-1107-1108-601", "bs", "instances_Train.json"),
    ("2d-anqing-402", "aq", "instances_Train.json"),
    ("2d-changxing-785", "cx", "instances_Train.json"),
    ("3d-to-2d-545", "d3", "2d_nc.json"),
    ("nc-91", "nc", "instances_Train.json"),
]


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


def map_legacy_to_v2(
    cname: str,
    orig_attrs: dict[str, Any] | None,
    src: str,
    is_vacuum: bool = False,
) -> tuple[dict[str, Any], bool]:
    """Return (v2_attrs, needs_review)."""
    at = orig_attrs or {}
    if cname == "box":
        pkg, mat, nr = "box", "cardboard", False
    elif cname == "bubble_box":
        pkg, mat, nr = "box", "foam", False
    elif cname == "box_in_bag":
        pkg, mat, nr = "box", "plastic", True
    elif cname == "mail":
        pkg, mat, nr = "mail", "paper", True
    elif cname == "bag":
        pkg, mat, nr = "bag", ("vacuum" if is_vacuum else "plastic"), (not is_vacuum)
    elif cname == "bubble_bag":
        pkg, mat, nr = "bag", ("vacuum" if is_vacuum else "bubble"), (not is_vacuum)
    else:
        raise ValueError(f"Unsupported legacy category: {cname!r}")

    if bool(at.get("roll", False)):
        pkg = "cylindrical"
        nr = True

    broken = bool(at.get("broken", False))
    damage = broken
    if broken:
        nr = True

    v2 = {
        "package_type": pkg,
        "material_type": mat,
        "damage": damage,
    }
    return v2, nr


def index_stage1_images(stage1_dir: Path) -> dict[str, tuple[str, Path]]:
    """Map `<tag>_<safe_stem>.jpg` -> (split, path) from data/stage1_5src_roi."""
    idx: dict[str, tuple[str, Path]] = {}
    for sp in ("train", "val"):
        for p in sorted((stage1_dir / "images" / sp).glob("*.jpg")):
            idx[p.name] = (sp, p)
    return idx


def stratified_split_source(
    img_keys: list[str],
    img_label_counts: dict[str, Counter[str]],
    val_ratio: float,
    rng: random.Random,
) -> set[str]:
    n_total = len(img_keys)
    n_val = max(1, round(n_total * val_ratio)) if n_total >= 2 else 0
    if n_val == 0:
        return set()

    total_lbl: Counter[str] = Counter()
    lbl_img_freq: Counter[str] = Counter()
    for ik in img_keys:
        for k, v in img_label_counts[ik].items():
            total_lbl[k] += v
            if v > 0:
                lbl_img_freq[k] += 1

    rare_keys = [k for k, f in lbl_img_freq.items() if 2 <= f <= 20]
    target: dict[str, float] = {}
    weights: dict[str, float] = {}
    for k, tot in total_lbl.items():
        if lbl_img_freq[k] >= 2:
            target[k] = max(1.0, tot * val_ratio) if k in rare_keys else tot * val_ratio
            weights[k] = 1.0 / max(1.0, float(tot))
        else:
            target[k] = 0.0
            weights[k] = 0.5

    def loss_fn(val_cnt: Counter[str], label_imgs_in_val: Counter[str]) -> float:
        score = 0.0
        for k, tgt in target.items():
            diff = float(val_cnt[k]) - tgt
            score += weights[k] * (diff * diff)
            if lbl_img_freq[k] >= 2 and label_imgs_in_val[k] >= lbl_img_freq[k]:
                score += 100.0
            if k in rare_keys and label_imgs_in_val[k] == 0:
                score += 5.0
        return score

    order = list(img_keys)
    rng.shuffle(order)
    val_set: set[str] = set()
    val_cnt: Counter[str] = Counter()
    val_img_freq: Counter[str] = Counter()
    remaining = set(order)

    while len(val_set) < n_val and remaining:
        best_ik = None
        best_s = float("inf")
        for ik in order:
            if ik not in remaining:
                continue
            cand_cnt = val_cnt + img_label_counts[ik]
            cand_freq = val_img_freq.copy()
            for k, v in img_label_counts[ik].items():
                if v > 0:
                    cand_freq[k] += 1
            s = loss_fn(cand_cnt, cand_freq)
            if s < best_s - 1e-12:
                best_s = s
                best_ik = ik
        assert best_ik is not None
        val_set.add(best_ik)
        remaining.remove(best_ik)
        val_cnt.update(img_label_counts[best_ik])
        for k, v in img_label_counts[best_ik].items():
            if v > 0:
                val_img_freq[k] += 1
    return val_set


def format_summary_md(records: list[dict[str, Any]], split_mode: str, dropped_roi: int) -> str:
    lines = [
        "# Stage 2 Dataset Split Summary (5 Curated Sources, ROI-Aligned)",
        "",
        f"- Split strategy: `{split_mode}`",
        f"- Dropped outside-ROI instances (>60% clipped): **{dropped_roi}**",
        "",
        "## Images & Instances by Source and Split",
        "| source | train imgs | val imgs | total imgs | train insts | val insts | total insts |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    sources = sorted({r["source"] for r in records})
    for src in [*sources, "TOTAL"]:
        sub = records if src == "TOTAL" else [r for r in records if r["source"] == src]
        tr = [r for r in sub if r["split"] == "train"]
        va = [r for r in sub if r["split"] == "val"]
        tr_imgs = len({r["image_path"] for r in tr})
        va_imgs = len({r["image_path"] for r in va})
        lines.append(
            f"| `{src}` | {tr_imgs} | {va_imgs} | {tr_imgs + va_imgs} | {len(tr)} | {len(va)} | {len(sub)} |"
        )

    lines.extend(["", "## Attribute Counts (Train vs Val)", "", "### `package_type`", "| class | train | val | total |", "|---|---:|---:|---:|"])
    for cls in PACKAGE_TYPES:
        tr_n = sum(1 for r in records if r["split"] == "train" and r["attributes"]["package_type"] == cls)
        va_n = sum(1 for r in records if r["split"] == "val" and r["attributes"]["package_type"] == cls)
        lines.append(f"| `{cls}` | {tr_n} | {va_n} | {tr_n + va_n} |")

    lines.extend(["", "### `material_type`", "| class | train | val | total |", "|---|---:|---:|---:|"])
    for cls in MATERIAL_TYPES:
        tr_n = sum(1 for r in records if r["split"] == "train" and r["attributes"]["material_type"] == cls)
        va_n = sum(1 for r in records if r["split"] == "val" and r["attributes"]["material_type"] == cls)
        lines.append(f"| `{cls}` | {tr_n} | {va_n} | {tr_n + va_n} |")

    lines.extend(["", "### Binary attributes (`true` count)", "| attr | train pos | val pos | total pos | pos rate |", "|---|---:|---:|---:|---:|"])
    for bk in BINARY_ATTRS:
        tr_n = sum(1 for r in records if r["split"] == "train" and r["attributes"][bk])
        va_n = sum(1 for r in records if r["split"] == "val" and r["attributes"][bk])
        tot = tr_n + va_n
        rate = 100.0 * tot / max(1, len(records))
        lines.append(f"| `{bk}` | {tr_n} | {va_n} | {tot} | {rate:.2f}% |")

    lines.extend([
        "",
        "## Known Legacy-COCO Caveats (before V2 human/VLM review)",
        "- `material_type=other` (0), `package_type=irregular` (0): not distinguished in legacy 5-class COCO; require CVAT/VLM V2 review to populate.",
    ])
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-root", default="/home/oddeye/data/AI-Dataset")
    ap.add_argument("--stage1-dir", default=str(ROOT / "data" / "stage1_5src_roi"))
    ap.add_argument("--out-dir", default=str(ROOT / "data" / "stage2_5src"))
    ap.add_argument("--vacuum-json", default="", help="Optional vacuum_ids.json (default: <out-dir>/vacuum_ids.json if present)")
    ap.add_argument("--split-mode", choices=("inherit_stage1", "stratified"), default="inherit_stage1")
    ap.add_argument("--val-ratio", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    src_root = Path(args.src_root)
    stage1_dir = Path(args.stage1_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    vac_keys: set[str] = set()
    vac_ids: set[int] = set()
    vac_path = Path(args.vacuum_json) if args.vacuum_json else (out_dir / "vacuum_ids.json")
    if vac_path.exists():
        vdata = json.loads(vac_path.read_text(encoding="utf-8"))
        raw_items = vdata if isinstance(vdata, list) else vdata.get("vacuum_keys", [])
        for it in raw_items:
            if isinstance(it, int) or (isinstance(it, str) and it.isdigit()):
                vac_ids.add(int(it))
            else:
                vac_keys.add(str(it))
        for it in (vdata.get("vacuum_ids", []) if isinstance(vdata, dict) else []):
            vac_ids.add(int(it))
        print(f"Loaded vacuum overrides from {vac_path}: {len(vac_keys)} keys, {len(vac_ids)} ids")

    s1_idx = index_stage1_images(stage1_dir)
    assert s1_idx, f"No images found under {stage1_dir}/images/{{train,val}}"

    records: list[dict[str, Any]] = []
    next_id = 1
    dropped_roi = 0

    for ds_name, tag, json_name in SOURCES:
        ds_dir = src_root / ds_name
        jf = ds_dir / "annotations" / json_name
        data = json.loads(jf.read_text(encoding="utf-8"))
        cat_name = {c["id"]: c["name"] for c in data["categories"]}
        anns_by_img: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for a in data["annotations"]:
            anns_by_img[int(a["image_id"])].append(a)

        orig_img_dir = ds_dir / "images" / "Train" if (ds_dir / "images" / "Train").is_dir() else ds_dir / "images" / "train"

        for im in data["images"]:
            fname = im["file_name"]
            safe_stem = Path(fname).stem.replace(":", "-")
            s1_name = f"{tag}_{safe_stem}.jpg"
            assert s1_name in s1_idx, f"Image {s1_name} not found in {stage1_dir}"
            s1_split, s1_img_path = s1_idx[s1_name]
            rel_img_path = s1_img_path.relative_to(ROOT).as_posix()

            with Image.open(s1_img_path) as pil:
                w, h = pil.size

            # Same ROI rect used when building stage1_5src_roi
            roi_rect = None
            if tag in ("d3", "nc"):
                roi_rect = (0.0, 0.0, 1200.0, float(h))
            elif tag == "bs":
                roi_rect = (230.0, 0.0, float(w), float(h))
            elif tag == "aq":
                with Image.open(orig_img_dir / fname) as orig_pil:
                    xmax = 1240.0 if is_aq_right_exposed(orig_pil.convert("RGB")) else float(w)
                roi_rect = (210.0, 0.0, xmax, float(h))

            for a in anns_by_img.get(int(im["id"]), []):
                cname = cat_name.get(int(a["category_id"]), "")
                if cname not in {"bag", "box", "mail", "bubble_bag", "box_in_bag", "bubble_box"}:
                    continue
                polys = []
                for seg in a.get("segmentation", []):
                    if isinstance(seg, list) and len(seg) >= 6:
                        pts = [(float(seg[i]), float(seg[i + 1])) for i in range(0, len(seg) - 1, 2)]
                        polys.append(pts)
                if not polys:
                    continue
                pts = max(polys, key=poly_area)
                pts = [(min(float(w), max(0.0, x)), min(float(h), max(0.0, y))) for x, y in pts]
                orig_a = poly_area(pts)
                if orig_a < 16.0:
                    dropped_roi += 1
                    continue

                if roi_rect is not None:
                    pts = clip_polygon_rect(pts, *roi_rect)
                    new_a = poly_area(pts)
                    if not pts or new_a / orig_a < 0.4 or new_a < 16.0:
                        dropped_roi += 1
                        continue
                else:
                    new_a = orig_a

                vac_key = f"{tag}|{fname}|{int(a['id'])}"
                is_vac = (vac_key in vac_keys) or (next_id in vac_ids)
                v2_attrs, needs_review = map_legacy_to_v2(cname, a.get("attributes"), tag, is_vacuum=is_vac)
                xs = [p[0] for p in pts]
                ys = [p[1] for p in pts]
                x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)

                records.append({
                    "id": next_id,
                    "source": tag,
                    "orig_dataset": ds_name,
                    "orig_ann_id": int(a["id"]),
                    "orig_file": fname,
                    "orig_category": cname,
                    "vacuum_key": vac_key,
                    "image_path": rel_img_path,
                    "width": w,
                    "height": h,
                    "polygon": [[round(x, 2), round(y, 2)] for x, y in pts],
                    "bbox": [round(x0, 2), round(y0, 2), round(x1 - x0, 2), round(y1 - y0, 2)],
                    "area": round(new_a, 2),
                    "split": s1_split,
                    "attributes": v2_attrs,
                    "needs_review": needs_review,
                })
                next_id += 1

    # Check if inherited Stage 1 split leaves any multi-image rare class with 0 val samples
    split_mode_used = args.split_mode
    if args.split_mode == "inherit_stage1":
        # Check rare observed classes in val
        for attr_group, vals in (("package_type", PACKAGE_TYPES), ("material_type", MATERIAL_TYPES)):
            for v in vals:
                tot = sum(1 for r in records if r["attributes"][attr_group] == v)
                va = sum(1 for r in records if r["split"] == "val" and r["attributes"][attr_group] == v)
                if tot >= 5 and va == 0:
                    print(f"NOTE: inherited Stage-1 split has 0 val for {attr_group}={v} (tot={tot}); switching to stratified split.")
                    split_mode_used = "stratified"
                    break
            if split_mode_used == "stratified":
                break

    if split_mode_used == "stratified":
        rng = random.Random(args.seed)
        by_src: dict[str, dict[str, Counter[str]]] = defaultdict(lambda: defaultdict(Counter))
        for r in records:
            ik = r["image_path"]
            at = r["attributes"]
            by_src[r["source"]][ik][f"pkg:{at['package_type']}"] += 1
            by_src[r["source"]][ik][f"mat:{at['material_type']}"] += 1
            for bk in BINARY_ATTRS:
                if at[bk]:
                    by_src[r["source"]][ik][f"bin:{bk}"] += 1
        val_imgs: set[str] = set()
        for src in sorted(by_src):
            val_imgs.update(stratified_split_source(sorted(by_src[src]), by_src[src], args.val_ratio, rng))
        for r in records:
            r["split"] = "val" if r["image_path"] in val_imgs else "train"

    tr_imgs = {r["image_path"] for r in records if r["split"] == "train"}
    va_imgs = {r["image_path"] for r in records if r["split"] == "val"}
    assert not (tr_imgs & va_imgs), "Train/val image leakage detected!"

    manifest_p = out_dir / "manifest.jsonl"
    with manifest_p.open("w", encoding="utf-8") as fout:
        for r in records:
            fout.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary_md = format_summary_md(records, split_mode_used, dropped_roi)
    summary_p = out_dir / "split_summary.md"
    summary_p.write_text(summary_md, encoding="utf-8")

    print(f"Saved {len(records)} instances ({len(tr_imgs)} train imgs, {len(va_imgs)} val imgs, overlap=0)")
    print(f"  manifest.jsonl   -> {manifest_p}")
    print(f"  split_summary.md -> {summary_p}\n")
    print(summary_md)


if __name__ == "__main__":
    main()
