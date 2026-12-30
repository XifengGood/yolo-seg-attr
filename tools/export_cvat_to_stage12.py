"""Export reviewed CVAT Project #1 (`seg-attr`) into aligned ROI-masked Stage 1
(YOLO11-seg) and Stage 2 (13-dim RGBM manifest.jsonl) datasets.

Outputs:
  - data/cvat_reviewed_5src/cvat_snapshot.json  (full raw backup from CVAT API)
  - data/stage1_5src_cvat_roi/                  (images/{train,val}, labels/{train,val}, data.yaml)
  - data/stage2_5src_cvat/                      (manifest.jsonl, split_summary.md)

Both Stage 1 and Stage 2 share the exact same ROI-masked images and stratified
image-level train/val split (0 image leakage across splits).

Usage:
  python3 tools/export_cvat_to_stage12.py
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]

TASK_TAG_MAP = {
    "2d-1105-1107-1108-601": "bs",
    "2d-anqing-402": "aq",
    "2d-changxing-785": "cx",
    "3d-to-2d-545": "d3",
    "nc-91": "nc",
}

PACKAGE_TYPES = ("box", "bag", "mail", "cylindrical", "irregular")
MATERIAL_TYPES = ("paper", "cardboard", "plastic", "bubble", "foam", "vacuum", "other")
BINARY_ATTRS = ("damage",)
GRAY = (114, 114, 114)

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def api_get(base_url: str, path: str, headers: dict[str, str]) -> Any:
    req = urllib.request.Request(f"{base_url}{path}", headers=headers)
    with OPENER.open(req, timeout=120) as resp:
        return json.loads(resp.read().decode("utf-8"))


def cvat_login(base_url: str, user: str, password: str) -> dict[str, str]:
    req = urllib.request.Request(
        f"{base_url}/api/auth/login",
        data=json.dumps({"username": user, "password": password}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with OPENER.open(req, timeout=30) as resp:
        tok = json.loads(resp.read().decode("utf-8"))["key"]
    return {"Authorization": f"Token {tok}", "Content-Type": "application/json"}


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

    rare_keys = [k for k, f in lbl_img_freq.items() if 2 <= f <= 25]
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


def resolve_host_image(cvat_frame_name: str, share_roots: dict[str, Path]) -> Path:
    rel = cvat_frame_name.replace("\\", "/").lstrip("/")
    for prefix, host_root in share_roots.items():
        if rel.startswith(prefix + "/"):
            p = host_root / rel[len(prefix) + 1 :]
            if p.is_file():
                return p
    raise FileNotFoundError(f"Cannot resolve CVAT frame path {cvat_frame_name!r}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cvat-url", default="http://127.0.0.1:8080")
    ap.add_argument("--user", default="admin")
    ap.add_argument("--password", default="admin1234")
    ap.add_argument("--project-id", type=int, default=1)
    ap.add_argument("--snap-dir", default=str(ROOT / "data" / "cvat_reviewed_5src"))
    ap.add_argument("--stage1-dir", default=str(ROOT / "data" / "stage1_5src_cvat_roi"))
    ap.add_argument("--stage2-dir", default=str(ROOT / "data" / "stage2_5src_cvat"))
    ap.add_argument("--val-ratio", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    share_roots = {
        "AI-Dataset": Path("/home/oddeye/data/AI-Dataset"),
        "yolo-seg-attr-data": ROOT / "data",
        "ml_data": Path("/home/ml_data"),
    }

    headers = cvat_login(args.cvat_url, args.user, args.password)
    lbl = api_get(args.cvat_url, f"/api/labels?project_id={args.project_id}", headers)["results"][0]
    spec_names = {int(a["id"]): a["name"] for a in lbl["attributes"]}
    tasks = sorted(
        api_get(args.cvat_url, f"/api/tasks?project_id={args.project_id}&page_size=100", headers)["results"],
        key=lambda t: int(t["id"]),
    )
    assert tasks, f"No tasks found in project {args.project_id}"

    snap_dir = Path(args.snap_dir)
    snap_dir.mkdir(parents=True, exist_ok=True)
    snapshot: dict[str, Any] = {"project_id": args.project_id, "label": lbl, "tasks": []}

    # 1. Pull all tasks, frames, and reviewed shapes from CVAT
    img_items: list[dict[str, Any]] = []
    dropped_roi = 0
    dropped_tiny = 0

    for t in tasks:
        tid = int(t["id"])
        tname = t["name"]
        tag = TASK_TAG_MAP.get(tname, tname[:4])
        meta = api_get(args.cvat_url, f"/api/tasks/{tid}/data/meta", headers)
        ann = api_get(args.cvat_url, f"/api/tasks/{tid}/annotations", headers)
        snapshot["tasks"].append({"task": t, "meta": meta, "annotations": ann})

        shapes_by_frame: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for sh in ann["shapes"]:
            if sh["type"] == "polygon":
                shapes_by_frame[int(sh["frame"])].append(sh)

        for fidx, finfo in enumerate(meta["frames"]):
            host_img = resolve_host_image(finfo["name"], share_roots)
            orig_fname = host_img.name
            safe_stem = Path(orig_fname).stem.replace(":", "-")
            out_fname = f"{tag}_{safe_stem}.jpg"
            w, h = int(finfo["width"]), int(finfo["height"])

            # Determine ROI mask rect (identical to previous ROI pipeline)
            roi_rect: tuple[float, float, float, float] | None = None
            mask_boxes: list[tuple[int, int, int, int]] = []
            if tag in ("d3", "nc"):
                roi_rect = (0.0, 0.0, 1200.0, float(h))
                mask_boxes.append((1200, 0, w, h))
            elif tag == "bs":
                roi_rect = (230.0, 0.0, float(w), float(h))
                mask_boxes.append((0, 0, 230, h))
            elif tag == "aq":
                with Image.open(host_img) as pil:
                    right_exp = is_aq_right_exposed(pil.convert("RGB"))
                xmax = 1240.0 if right_exp else float(w)
                roi_rect = (210.0, 0.0, xmax, float(h))
                mask_boxes.append((0, 0, 210, h))
                if right_exp:
                    mask_boxes.append((1240, 0, w, h))

            insts: list[dict[str, Any]] = []
            for sh in shapes_by_frame.get(fidx, []):
                raw_pts = sh["points"]
                if len(raw_pts) < 6:
                    dropped_tiny += 1
                    continue
                pts = [(min(float(w), max(0.0, float(raw_pts[i]))), min(float(h), max(0.0, float(raw_pts[i + 1])))) for i in range(0, len(raw_pts) - 1, 2)]
                orig_a = poly_area(pts)
                if orig_a < 16.0:
                    dropped_tiny += 1
                    continue
                if roi_rect is not None:
                    pts = clip_polygon_rect(pts, *roi_rect)
                    new_a = poly_area(pts)
                    if not pts or new_a / orig_a < 0.4 or new_a < 16.0:
                        dropped_roi += 1
                        continue
                else:
                    new_a = orig_a

                amap = {spec_names[int(a["spec_id"])]: str(a["value"]).strip() for a in sh.get("attributes", []) if int(a["spec_id"]) in spec_names}
                pkg = amap["package_type"]
                mat = amap["material_type"]
                dmg = amap.get("damage", "false").lower() == "true"
                nr = amap.get("needs_review", "false").lower() == "true"
                assert pkg in PACKAGE_TYPES, f"Invalid package_type {pkg!r} in task {tid} shape {sh['id']}"
                assert mat in MATERIAL_TYPES, f"Invalid material_type {mat!r} in task {tid} shape {sh['id']}"

                insts.append({
                    "cvat_shape_id": int(sh["id"]),
                    "pts": pts,
                    "area": new_a,
                    "attributes": {"package_type": pkg, "material_type": mat, "damage": dmg},
                    "needs_review": nr,
                })

            img_items.append({
                "source": tag,
                "task_id": tid,
                "task_name": tname,
                "frame": fidx,
                "host_img": host_img,
                "orig_file": orig_fname,
                "out_fname": out_fname,
                "width": w,
                "height": h,
                "mask_boxes": mask_boxes,
                "insts": insts,
            })

    snap_p = snap_dir / "cvat_snapshot.json"
    snap_p.write_text(json.dumps(snapshot, ensure_ascii=False), encoding="utf-8")
    print(f"Saved CVAT snapshot -> {snap_p} ({snap_p.stat().st_size / 1e6:.2f} MB)", flush=True)

    # 2. Stratified image-level train/val split per source (shared by Stage 1 & Stage 2)
    rng = random.Random(args.seed)
    by_src: dict[str, dict[str, Counter[str]]] = defaultdict(lambda: defaultdict(Counter))
    for it in img_items:
        ik = it["out_fname"]
        if not it["insts"]:
            by_src[it["source"]][ik]["empty"] += 1
        for ins in it["insts"]:
            at = ins["attributes"]
            by_src[it["source"]][ik][f"pkg:{at['package_type']}"] += 1
            by_src[it["source"]][ik][f"mat:{at['material_type']}"] += 1
            if at["damage"]:
                by_src[it["source"]][ik]["bin:damage"] += 1

    val_imgs: set[str] = set()
    for src in sorted(by_src):
        val_imgs.update(stratified_split_source(sorted(by_src[src]), by_src[src], args.val_ratio, rng))

    # 3. Write ROI-masked Stage 1 dataset + Stage 2 manifest.jsonl
    s1_dir = Path(args.stage1_dir)
    if s1_dir.exists():
        shutil.rmtree(s1_dir)
    for sp in ("train", "val"):
        (s1_dir / "images" / sp).mkdir(parents=True, exist_ok=True)
        (s1_dir / "labels" / sp).mkdir(parents=True, exist_ok=True)

    s2_dir = Path(args.stage2_dir)
    s2_dir.mkdir(parents=True, exist_ok=True)

    s2_records: list[dict[str, Any]] = []
    next_id = 1
    s1_img_cnt: dict[str, Counter[str]] = defaultdict(Counter)
    s1_inst_cnt: dict[str, Counter[str]] = defaultdict(Counter)

    for it in img_items:
        sp = "val" if it["out_fname"] in val_imgs else "train"
        dst_img = s1_dir / "images" / sp / it["out_fname"]
        dst_lbl = s1_dir / "labels" / sp / f"{Path(it['out_fname']).stem}.txt"
        w, h = it["width"], it["height"]

        # Apply ROI gray mask only on frames with parcels; keep empty background frames unmasked as true negatives
        with Image.open(it["host_img"]) as pil:
            rgb = pil.convert("RGB")
            if it["mask_boxes"] and it["insts"]:
                draw = ImageDraw.Draw(rgb)
                for box in it["mask_boxes"]:
                    draw.rectangle(box, fill=GRAY)
            rgb.save(dst_img, quality=95)

        # Write Stage 1 single-class YOLO-seg label
        lbl_lines: list[str] = []
        rel_img_path = dst_img.relative_to(ROOT).as_posix()
        for ins in it["insts"]:
            pts = ins["pts"]
            coords = " ".join(f"{x / w:.6f} {y / h:.6f}" for x, y in pts)
            lbl_lines.append(f"0 {coords}")

            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
            s2_records.append({
                "id": next_id,
                "cvat_shape_id": ins["cvat_shape_id"],
                "source": it["source"],
                "orig_dataset": it["task_name"],
                "orig_file": it["orig_file"],
                "image_path": rel_img_path,
                "width": w,
                "height": h,
                "polygon": [[round(x, 2), round(y, 2)] for x, y in pts],
                "bbox": [round(x0, 2), round(y0, 2), round(x1 - x0, 2), round(y1 - y0, 2)],
                "area": round(ins["area"], 2),
                "split": sp,
                "attributes": ins["attributes"],
                "needs_review": ins["needs_review"],
            })
            next_id += 1

        dst_lbl.write_text("\n".join(lbl_lines) + ("\n" if lbl_lines else ""), encoding="utf-8")
        s1_img_cnt[it["source"]][sp] += 1
        s1_inst_cnt[it["source"]][sp] += len(it["insts"])

    # Write Stage 1 data.yaml
    data_yaml = (
        f"path: {s1_dir.resolve().as_posix()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"nc: 1\n"
        f"names:\n"
        f"  0: package\n"
    )
    (s1_dir / "data.yaml").write_text(data_yaml, encoding="utf-8")

    # Verify zero leakage
    tr_imgs = {r["image_path"] for r in s2_records if r["split"] == "train"}
    va_imgs = {r["image_path"] for r in s2_records if r["split"] == "val"}
    assert not (tr_imgs & va_imgs), "Train/val leakage detected!"

    # Write Stage 2 manifest.jsonl
    manifest_p = s2_dir / "manifest.jsonl"
    with manifest_p.open("w", encoding="utf-8") as fout:
        for r in s2_records:
            fout.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Write split summary report
    lines = [
        "# Reviewed CVAT 5-Source Dataset Summary (Aligned Stage 1 + Stage 2)",
        "",
        f"- Stage 1 dir: `{s1_dir.relative_to(ROOT).as_posix()}`",
        f"- Stage 2 manifest: `{manifest_p.relative_to(ROOT).as_posix()}`",
        f"- Dropped outside-ROI (>60% clipped): **{dropped_roi}**, tiny (<16px²): **{dropped_tiny}**",
        "",
        "## Images & Instances by Source (Train / Val)",
        "| source | train imgs | val imgs | total imgs | train insts | val insts | total insts |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    sources = sorted(s1_img_cnt.keys())
    tot_ti = tot_vi = tot_ta = tot_va = 0
    for src in sources:
        ti, vi = s1_img_cnt[src]["train"], s1_img_cnt[src]["val"]
        ta, va = s1_inst_cnt[src]["train"], s1_inst_cnt[src]["val"]
        tot_ti += ti; tot_vi += vi; tot_ta += ta; tot_va += va
        lines.append(f"| `{src}` | {ti} | {vi} | {ti + vi} | {ta} | {va} | {ta + va} |")
    lines.append(f"| **TOTAL** | **{tot_ti}** | **{tot_vi}** | **{tot_ti + tot_vi}** | **{tot_ta}** | **{tot_va}** | **{tot_ta + tot_va}** |")

    lines.extend(["", "## Stage 2 Attribute Distribution (Train vs Val)", "", "### `package_type`", "| class | train | val | total |", "|---|---:|---:|---:|"])
    for c in PACKAGE_TYPES:
        tr_n = sum(1 for r in s2_records if r["split"] == "train" and r["attributes"]["package_type"] == c)
        va_n = sum(1 for r in s2_records if r["split"] == "val" and r["attributes"]["package_type"] == c)
        lines.append(f"| `{c}` | {tr_n} | {va_n} | {tr_n + va_n} |")

    lines.extend(["", "### `material_type`", "| class | train | val | total |", "|---|---:|---:|---:|"])
    for c in MATERIAL_TYPES:
        tr_n = sum(1 for r in s2_records if r["split"] == "train" and r["attributes"]["material_type"] == c)
        va_n = sum(1 for r in s2_records if r["split"] == "val" and r["attributes"]["material_type"] == c)
        lines.append(f"| `{c}` | {tr_n} | {va_n} | {tr_n + va_n} |")

    lines.extend(["", "### `damage`", "| attr | train pos | val pos | total pos | pos rate |", "|---|---:|---:|---:|---:|"])
    tr_d = sum(1 for r in s2_records if r["split"] == "train" and r["attributes"]["damage"])
    va_d = sum(1 for r in s2_records if r["split"] == "val" and r["attributes"]["damage"])
    tot_d = tr_d + va_d
    lines.append(f"| `damage` | {tr_d} | {va_d} | {tot_d} | {100.0 * tot_d / max(1, len(s2_records)):.2f}% |")

    summary_md = "\n".join(lines) + "\n"
    (s2_dir / "split_summary.md").write_text(summary_md, encoding="utf-8")
    (s1_dir / "summary.md").write_text(summary_md, encoding="utf-8")
    print(summary_md)


if __name__ == "__main__":
    main()
