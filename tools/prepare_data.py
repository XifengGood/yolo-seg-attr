"""Merge the 4 COCO datasets -> unified 5-class / 2-attribute dataset.

Outputs (under data/):
  yolo/images/{train,val}/*.jpg     hard links (fallback: copy) to the original images
  yolo/labels/{train,val}/*.txt     standard YOLO-seg: "cls x1 y1 x2 y2 ..." (normalized)
  yolo/attrs/{train,val}/*.txt      one line per instance, same order as labels: "broken roll"
  yolo/data.yaml                    ultralytics dataset config
  coco/{train,val}.json             merged COCO with remapped categories + attributes (for eval)
  split_report.md                   statistics per split / source / class / attribute
  empty_images.txt                  images without annotations (kept as negatives, please review)

Usage:  .\\.env\\python.exe tools\\prepare_data.py [--val-ratio 0.2] [--seed 0] [--copy]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data"

# source dir name -> short ASCII prefix used in output filenames
SOURCES = {
    "2d-安庆-402张": "aq",
    "2d新规则-长兴-785张": "cx",
    "3d转2d-545": "d3",
    "nc-91张": "nc",
}

CLASS_NAMES_5 = ["bag", "box", "mail", "bubble_bag", "bubble_box"]
CLASS_NAMES_6 = ["bag", "box", "mail", "bubble_bag", "bubble_box", "vacuum_bag"]
# original COCO category name -> new class id (box_in_bag merged into bag, see README)
NAME_MAP = {"bag": 0, "box": 1, "mail": 2, "bubble_bag": 3, "box_in_bag": 0, "bubble_box": 4, "vacuum_bag": 5}
ATTRS = ["broken", "roll"]

TS_RE = re.compile(r"(\d{4})-(\d{2})-(\d{2})_(\d{2})[-_](\d{2})[-_](\d{2})\.(\d{3})")
BLOCK_GAP_S = 30.0   # new time block when consecutive frames are further apart than this
BLOCK_MAX = 40       # cap block size so a long burst can't dominate the split


def parse_ts(name: str) -> float:
    m = TS_RE.search(name)
    if not m:
        raise ValueError(f"cannot parse timestamp from {name}")
    g = list(map(int, m.groups()))
    return dt.datetime(*g[:6], g[6] * 1000).timestamp()


def poly_area(xy: np.ndarray) -> float:
    x, y = xy[:, 0], xy[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))


def load_source(src_dir: Path, prefix: str, warnings: list[str], vacuum_keys: set[str]) -> list[dict]:
    jsons = list(src_dir.rglob("annotations/*.json"))
    assert len(jsons) == 1, f"{src_dir}: expected 1 annotation json, got {jsons}"
    jf = jsons[0]
    img_dir = jf.parent.parent / "images" / "Train"
    d = json.loads(jf.read_text(encoding="utf-8"))
    cat_name = {c["id"]: c["name"] for c in d["categories"]}

    anns_by_img = defaultdict(list)
    for a in d["annotations"]:
        anns_by_img[a["image_id"]].append(a)

    records = []
    for im in d["images"]:
        path = img_dir / im["file_name"]
        if not path.exists():
            warnings.append(f"[{prefix}] missing image file: {path}")
            continue
        with Image.open(path) as pil:
            w, h = pil.size
        if (w, h) != (im["width"], im["height"]):
            warnings.append(f"[{prefix}] size mismatch {im['file_name']}: json {im['width']}x{im['height']} vs file {w}x{h}")

        insts = []
        for a in anns_by_img.get(im["id"], []):
            name = cat_name.get(a["category_id"])
            if name not in NAME_MAP:
                warnings.append(f"[{prefix}] {im['file_name']}: dropped instance of unused category '{name}'")
                continue
            key = f"{prefix}|{im['file_name']}|{a['id']}"
            if name in ("bag", "bubble_bag") and key in vacuum_keys:
                name = "vacuum_bag"
            polys = [np.asarray(p, dtype=np.float64).reshape(-1, 2) for p in a["segmentation"] if len(p) >= 6]
            if not polys:
                warnings.append(f"[{prefix}] {im['file_name']}: ann {a['id']} has no valid polygon, dropped")
                continue
            if len(polys) > 1:
                warnings.append(f"[{prefix}] {im['file_name']}: ann {a['id']} has {len(polys)} polygons, kept largest")
            poly = max(polys, key=poly_area)
            poly[:, 0] = poly[:, 0].clip(0, w)
            poly[:, 1] = poly[:, 1].clip(0, h)
            if poly_area(poly) < 16:
                warnings.append(f"[{prefix}] {im['file_name']}: ann {a['id']} degenerate after clipping, dropped")
                continue
            at = a.get("attributes") or {}
            insts.append({
                "cls": NAME_MAP[name],
                "poly": poly,
                "attrs": [int(bool(at.get(k, False))) for k in ATTRS],
            })

        records.append({
            "src": prefix,
            "path": path,
            "out_name": f"{prefix}_{Path(im['file_name']).stem}",
            "w": w, "h": h,
            "ts": parse_ts(im["file_name"]),
            "insts": insts,
        })
    return records


def load_ext_source(ext_dir: Path, n_mail: int, n_bbox: int, warnings: list[str]) -> list[dict]:
    """Load & stratify-sample ~n_mail mail images + ~n_bbox bubble_box images from 3D_train_mail_bubble_box.
    All attribute labels are set to [-1, -1] (ignored by AttrSegmentationLoss).
    """
    # Map sanitized filename -> actual image path per sub-dataset
    sub_dirs = sorted({p.parent.parent for p in ext_dir.rglob("annotations/*_selected.json")})
    pool_by_sub: dict[str, list[dict]] = defaultdict(list)

    for sub in sub_dirs:
        sub_tag = sub.name[:12].replace("-", "").replace("_", "")
        # Index all jpgs under this sub-dataset by filename
        img_lookup = {p.name: p for p in (sub / "images").rglob("*.jpg")}
        seen_files: set[str] = set()

        for jf in sorted((sub / "annotations").glob("*_selected.json")):
            d = json.loads(jf.read_text(encoding="utf-8"))
            cat_name = {c["id"]: c["name"] for c in d["categories"]}
            anns_by_img = defaultdict(list)
            for a in d["annotations"]:
                anns_by_img[a["image_id"]].append(a)

            for im in d["images"]:
                sanitized = im["file_name"].replace(":", "-")
                if sanitized in seen_files:
                    continue
                path = img_lookup.get(sanitized)
                if path is None:
                    continue
                seen_files.add(sanitized)

                w, h = int(im["width"]), int(im["height"])
                insts = []
                for a in anns_by_img.get(im["id"], []):
                    name = cat_name.get(a["category_id"])
                    if name not in NAME_MAP:
                        continue
                    polys = [np.asarray(p, dtype=np.float64).reshape(-1, 2) for p in a["segmentation"] if len(p) >= 6]
                    if not polys:
                        continue
                    poly = max(polys, key=poly_area)
                    poly[:, 0] = poly[:, 0].clip(0, w)
                    poly[:, 1] = poly[:, 1].clip(0, h)
                    if poly_area(poly) < 16:
                        continue
                    insts.append({
                        "cls": NAME_MAP[name],
                        "poly": poly,
                        "attrs": [-1, -1],  # no broken/roll annotations -> ignore in attr loss
                    })
                if not insts:
                    continue
                try:
                    ts = parse_ts(sanitized)
                except ValueError:
                    ts = float(len(pool_by_sub[sub.name]))
                pool_by_sub[sub.name].append({
                    "src": "ext",
                    "sub": sub.name,
                    "path": path,
                    "out_name": f"ext_{sub_tag}_{Path(sanitized).stem}",
                    "w": w, "h": h,
                    "ts": ts,
                    "insts": insts,
                    "has_mail": any(x["cls"] == 2 for x in insts),
                    "has_bbox": any(x["cls"] == 4 for x in insts),
                })

    def stratified_pick(flag_key: str, target_n: int, already: set[str]) -> list[dict]:
        buckets = {
            s: sorted([r for r in recs if r[flag_key] and r["out_name"] not in already], key=lambda r: r["ts"])
            for s, recs in pool_by_sub.items()
        }
        buckets = {s: v for s, v in buckets.items() if v}
        if not buckets or target_n <= 0:
            return []
        # Allocate quota evenly with water-filling across sub-datasets
        rem_quota = target_n
        alloc = {s: 0 for s in buckets}
        rem_subs = list(buckets.keys())
        while rem_quota > 0 and rem_subs:
            share = max(1, rem_quota // len(rem_subs))
            next_subs = []
            for s in rem_subs:
                avail = len(buckets[s]) - alloc[s]
                take = min(avail, share, rem_quota)
                alloc[s] += take
                rem_quota -= take
                if alloc[s] < len(buckets[s]):
                    next_subs.append(s)
            rem_subs = next_subs
        picked = []
        for s, k in alloc.items():
            if k <= 0:
                continue
            arr = buckets[s]
            # Evenly spaced indices across sorted timestamps to minimize burst duplicates
            idxs = np.linspace(0, len(arr) - 1, k, dtype=int)
            for i in idxs:
                picked.append(arr[int(i)])
        return picked

    chosen: list[dict] = []
    chosen_names: set[str] = set()
    for r in stratified_pick("has_mail", n_mail, chosen_names):
        chosen.append(r)
        chosen_names.add(r["out_name"])
    for r in stratified_pick("has_bbox", n_bbox, chosen_names):
        chosen.append(r)
        chosen_names.add(r["out_name"])
    return chosen


def make_blocks(records: list[dict]) -> list[list[int]]:
    """Group indices (of records from ONE source) into contiguous time blocks."""
    order = sorted(range(len(records)), key=lambda i: records[i]["ts"])
    blocks, cur, last = [], [], None
    for i in order:
        t = records[i]["ts"]
        if cur and (t - last > BLOCK_GAP_S or len(cur) >= BLOCK_MAX):
            blocks.append(cur)
            cur = []
        cur.append(i)
        last = t
    if cur:
        blocks.append(cur)
    return blocks


def block_vector(records, idxs, n_cls: int) -> np.ndarray:
    """[n_images, inst per class (n_cls), positives per attr (2)]"""
    v = np.zeros(1 + n_cls + len(ATTRS))
    v[0] = len(idxs)
    for i in idxs:
        for ins in records[i]["insts"]:
            v[1 + ins["cls"]] += 1
            for k, a in enumerate(ins["attrs"]):
                if a > 0:
                    v[1 + n_cls + k] += a
    return v


def search_split(records, val_ratio, seed, n_cls: int, trials=4000):
    """Random search over block -> val assignments; minimise deviation from val_ratio
    for (a) images per source, (b) instances per class, (c) attribute positives."""
    by_src = defaultdict(list)
    for i, r in enumerate(records):
        by_src[r["src"]].append(i)

    src_blocks = {}
    for s, idxs in by_src.items():
        sub = [records[i] for i in idxs]
        src_blocks[s] = [([idxs[j] for j in b], block_vector(records, [idxs[j] for j in b], n_cls)) for b in make_blocks(sub)]

    total = sum(v for bl in src_blocks.values() for _, v in bl)
    # rare targets get more weight; zero totals are ignored
    w = np.ones_like(total)
    w[0] = 0  # image count is handled per source below
    for k in range(1, len(total)):
        if total[k] > 0:
            w[k] = 1.0 + 3.0 * (total[k] < 200)

    rng = random.Random(seed)
    best, best_score = None, 1e18
    for _ in range(trials):
        val_blocks, val_vec, score = [], np.zeros_like(total), 0.0
        for s, bl in src_blocks.items():
            n_src = sum(v[0] for _, v in bl)
            order = list(range(len(bl)))
            rng.shuffle(order)
            got = 0
            for j in order:
                if got >= val_ratio * n_src:
                    break
                val_blocks.append(j if False else bl[j][0])
                val_vec += bl[j][1]
                got += bl[j][1][0]
            score += 4.0 * abs(got / n_src - val_ratio)
        ratio = np.divide(val_vec, total, out=np.full_like(total, val_ratio), where=total > 0)
        score += float(np.sum(w * np.abs(ratio - val_ratio)))
        if score < best_score:
            best_score, best = score, val_blocks
    val_set = {i for b in best for i in b}
    n_blocks = {s: len(bl) for s, bl in src_blocks.items()}
    return val_set, best_score, n_blocks


def place_image(src: Path, dst: Path, copy: bool):
    if dst.exists():
        dst.unlink()
    if not copy:
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-ratio", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--copy", action="store_true", help="copy images instead of hard-linking")
    ap.add_argument("--vacuum-json", default="", help="Optional vacuum_ids.json to split vacuum_bag out of bubble_bag")
    ap.add_argument("--ext-dir", default="", help="Optional 3D_train_mail_bubble_box directory to sample extra mail/bubble_box")
    ap.add_argument("--ext-mail", type=int, default=400, help="Target mail images to sample from --ext-dir")
    ap.add_argument("--ext-bbox", type=int, default=400, help="Target bubble_box images to sample from --ext-dir")
    args = ap.parse_args()

    vacuum_keys: set[str] = set()
    vac_path = Path(args.vacuum_json) if args.vacuum_json else (OUT / "vacuum_ids.json")
    if vac_path.exists():
        vdata = json.loads(vac_path.read_text(encoding="utf-8"))
        vacuum_keys = set(vdata if isinstance(vdata, list) else vdata.get("vacuum_keys", []))
        print(f"loaded {len(vacuum_keys)} vacuum_bag overrides from {vac_path}")

    CLASS_NAMES = CLASS_NAMES_6 if vacuum_keys else CLASS_NAMES_5

    warnings: list[str] = []
    records = []
    for d, p in SOURCES.items():
        recs = load_source(ROOT / d, p, warnings, vacuum_keys)
        print(f"loaded {d:<20} -> {p}: {len(recs)} images, {sum(len(r['insts']) for r in recs)} instances")
        records += recs

    ext_path = Path(args.ext_dir) if args.ext_dir else (ROOT / "3D_train_mail_bubble_box")
    has_ext = False
    if ext_path.exists() and (args.ext_mail > 0 or args.ext_bbox > 0):
        ext_recs = load_ext_source(ext_path, args.ext_mail, args.ext_bbox, warnings)
        print(f"loaded {ext_path.name:<20} -> ext: {len(ext_recs)} images, {sum(len(r['insts']) for r in ext_recs)} instances")
        records += ext_recs
        has_ext = len(ext_recs) > 0

    val_set, score, n_blocks = search_split(records, args.val_ratio, args.seed, len(CLASS_NAMES))
    print(f"time blocks per source: {n_blocks}; split score {score:.3f}")

    # ---------- write outputs ----------
    yolo = OUT / "yolo"
    for sub in ("images", "labels", "attrs"):
        for sp in ("train", "val"):
            dd = yolo / sub / sp
            if dd.exists():
                shutil.rmtree(dd)
            dd.mkdir(parents=True)
    (OUT / "coco").mkdir(parents=True, exist_ok=True)

    coco = {sp: {"images": [], "annotations": [],
                 "categories": [{"id": i, "name": n} for i, n in enumerate(CLASS_NAMES)],
                 "info": {"attributes": ATTRS, "description": "5class-2attr merged, category ids 0..4"}}
            for sp in ("train", "val")}
    stats = {sp: defaultdict(Counter) for sp in ("train", "val")}
    empty = []
    ann_id = 1
    for i, r in enumerate(sorted(records, key=lambda r: (r["src"], r["ts"]))):
        sp = "val" if records.index(r) in val_set else "train"
        fname = r["out_name"] + ".jpg"
        place_image(r["path"], yolo / "images" / sp / fname, args.copy)
        lab_lines, attr_lines = [], []
        img_id = len(coco[sp]["images"]) + 1
        coco[sp]["images"].append({"id": img_id, "file_name": fname, "width": r["w"], "height": r["h"],
                                   "source": r["src"], "original": str(r["path"].relative_to(ROOT))})
        for ins in r["insts"]:
            p = ins["poly"]
            norm = (p / [r["w"], r["h"]]).reshape(-1)
            lab_lines.append(f"{ins['cls']} " + " ".join(f"{v:.6f}" for v in norm))
            attr_lines.append(" ".join(map(str, ins["attrs"])))
            x0, y0 = p.min(0)
            x1, y1 = p.max(0)
            coco[sp]["annotations"].append({
                "id": ann_id, "image_id": img_id, "category_id": ins["cls"],
                "segmentation": [p.reshape(-1).round(2).tolist()],
                "area": round(poly_area(p), 2), "bbox": [round(x0, 2), round(y0, 2), round(x1 - x0, 2), round(y1 - y0, 2)],
                "iscrowd": 0, "attributes": dict(zip(ATTRS, ins["attrs"])),
            })
            ann_id += 1
            st = stats[sp]
            st["cls"][CLASS_NAMES[ins["cls"]]] += 1
            st["src_inst"][r["src"]] += 1
            for k, a in zip(ATTRS, ins["attrs"]):
                if a > 0:
                    st["attr"][k] += a
                    st["attr_by_cls"][f"{k}|{CLASS_NAMES[ins['cls']]}"] += a
        (yolo / "labels" / sp / (r["out_name"] + ".txt")).write_text("\n".join(lab_lines), encoding="utf-8")
        (yolo / "attrs" / sp / (r["out_name"] + ".txt")).write_text("\n".join(attr_lines), encoding="utf-8")
        stats[sp]["src_img"][r["src"]] += 1
        if not r["insts"]:
            empty.append(f"{sp}\t{fname}\t{r['path'].relative_to(ROOT)}")

    for sp in ("train", "val"):
        (OUT / "coco" / f"{sp}.json").write_text(json.dumps(coco[sp], ensure_ascii=False), encoding="utf-8")

    (yolo / "data.yaml").write_text(
        "# generated by tools/prepare_data.py\n"
        f"path: {yolo.as_posix()}\n"
        "train: images/train\nval: images/val\n"
        f"nc: {len(CLASS_NAMES)}\n"
        "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASS_NAMES)) +
        f"# per-instance attributes (same line order as labels) in attrs/<split>/*.txt: {' '.join(ATTRS)}\n",
        encoding="utf-8")
    (OUT / "empty_images.txt").write_text("\n".join(empty), encoding="utf-8")

    # ---------- report ----------
    def row(key, items):
        out = []
        for it in items:
            tr, va = stats["train"][key][it], stats["val"][key][it]
            tot = tr + va
            out.append(f"| {it} | {tr} | {va} | {tot} | {va / tot:.0%} |" if tot else f"| {it} | 0 | 0 | 0 | - |")
        return out

    srcs = list(SOURCES.values()) + (["ext"] if has_ext else [])
    lines = [f"# Split report (val_ratio={args.val_ratio}, seed={args.seed}, score={score:.3f})", "",
             f"Time blocks: gap > {BLOCK_GAP_S:.0f}s or > {BLOCK_MAX} frames -> new block. Blocks per source: {n_blocks}", "",
             "## Images per source", "| source | train | val | total | val% |", "|---|---|---|---|---|", *row("src_img", srcs), "",
             "## Instances per source", "| source | train | val | total | val% |", "|---|---|---|---|---|", *row("src_inst", srcs), "",
             "## Instances per class", "| class | train | val | total | val% |", "|---|---|---|---|---|", *row("cls", CLASS_NAMES), "",
             "## Attribute positives", "| attr | train | val | total | val% |", "|---|---|---|---|---|", *row("attr", ATTRS), "",
             "## Attribute positives by class", "| attr\\|class | train | val | total | val% |", "|---|---|---|---|---|",
             *row("attr_by_cls", [f"{a}|{c}" for a in ATTRS for c in CLASS_NAMES if stats['train']['attr_by_cls'][f'{a}|{c}'] + stats['val']['attr_by_cls'][f'{a}|{c}']]), "",
             f"## Empty images ({len(empty)}) - kept as negatives, see empty_images.txt", "",
             f"## Warnings ({len(warnings)})", *[f"- {w}" for w in warnings[:200]]]
    (OUT / "split_report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
