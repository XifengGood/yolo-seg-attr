"""Prune redundant induction-station (2D) singles and short-interval 3D bursts,
then replace the 5 Tasks inside CVAT Project #1 (`seg-attr`).

Original datasets under `/home/oddeye/data/AI-Dataset/train/` are NEVER modified.

Pruning policy:
  - nc-91 (nc): keep 100% (91 imgs).
  - 2D stations (bs, aq, cx):
      * Must-keep 100%: frames with rare/defect attrs (damage, cylindrical, mail,
        foam, vacuum, paper, irregular, other), bubble bags, multi-package (>=2),
        or empty negatives (0 insts).
      * Routine single-package frames (plain 1x box/cardboard or 1x bag/plastic):
        1) Timestamp burst dedupe (drop frames within `dt_2d` seconds of any kept frame).
        2) Farthest-point visual diversity sampling (MaxMin on parcel crop RGB+size+pos
           descriptor) up to `max_plain_box` + `max_plain_bag` per station.
  - 3D dense (d3):
      * Must-keep 100%: all rare/defect frames + empty negatives.
      * Routine dense frames: timestamp burst dedupe (keep only if >= `dt_3d` seconds
        away from every already-kept frame, greedily in chronological order).

Outputs under `data/cvat_pruned_5src/`:
  - selected_files.json : exact kept filenames per dataset + keep reason
  - prune_report.md     : before/after table & attribute retention audit

Usage:
  python3 tools/prune_and_import_cvat.py --dry-run
  python3 tools/prune_and_import_cvat.py --replace
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]

SOURCES = [
    ("2d-1105-1107-1108-601", "bs", "instances_Train.json", 100),
    ("2d-anqing-402", "aq", "instances_Train.json", 100),
    ("2d-changxing-785", "cx", "instances_Train.json", 100),
    ("3d-to-2d-545", "d3", "2d_nc.json", 100),
    ("nc-91", "nc", "instances_Train.json", 100),
]

VALID_CATS = {"bag", "box", "mail", "bubble_bag", "box_in_bag", "bubble_box"}
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def api_req(
    base_url: str,
    method: str,
    path: str,
    headers: dict[str, str],
    payload: Any | None = None,
) -> tuple[int, Any]:
    data = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(f"{base_url}{path}", data=data, headers=headers, method=method)
    try:
        with OPENER.open(req, timeout=120) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, (json.loads(raw) if raw.strip() else {})
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} {method} {path}: {body[:800]}") from exc


def cvat_login(base_url: str, user: str, password: str) -> dict[str, str]:
    _, data = api_req(
        base_url,
        "POST",
        "/api/auth/login",
        {"Content-Type": "application/json"},
        {"username": user, "password": password},
    )
    return {"Authorization": f"Token {data['key']}", "Content-Type": "application/json"}


def wait_request(base_url: str, headers: dict[str, str], rq_id: str, timeout_s: int = 600) -> dict[str, Any]:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        _, st = api_req(base_url, "GET", f"/api/requests/{rq_id}", headers)
        status = st.get("status", "")
        if status == "finished":
            return st
        if status == "failed":
            raise RuntimeError(f"CVAT request {rq_id} failed: {st}")
        time.sleep(1.5)
    raise TimeoutError(f"Timed out waiting for CVAT request {rq_id}")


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


def parse_timestamp(fn: str) -> float | None:
    m = re.search(r"(\d{4}-\d{2}-\d{2})_(\d{2})[-_](\d{2})[-_](\d{2})(?:\.(\d+))?", fn)
    if not m:
        return None
    d, H, M, S, ms = m.groups()
    ms_i = int((ms or "0").ljust(3, "0")[:3])
    return datetime.fromisoformat(f"{d}T{H}:{M}:{S}.{ms_i:03d}").timestamp()


def load_vacuum_keys(vac_path: Path, manifest_path: Path) -> set[str]:
    keys: set[str] = set()
    if vac_path.exists():
        vdata = json.loads(vac_path.read_text(encoding="utf-8"))
        raw_items = vdata if isinstance(vdata, list) else vdata.get("vacuum_keys", [])
        keys.update(str(x) for x in raw_items if not isinstance(x, int))
    elif manifest_path.exists():
        with manifest_path.open("r", encoding="utf-8") as fin:
            for line in fin:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if rec.get("attributes", {}).get("material_type") == "vacuum" and rec.get("vacuum_key"):
                    keys.add(str(rec["vacuum_key"]))
    return keys


def map_legacy_to_v21(
    cname: str,
    orig_attrs: dict[str, Any] | None,
    is_vacuum: bool = False,
) -> dict[str, Any]:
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

    damage = bool(at.get("broken", False))
    if damage:
        nr = True

    return {
        "package_type": pkg,
        "material_type": mat,
        "damage": damage,
        "needs_review": nr,
    }


def extract_visual_feature(img_path: Path, pts: list[tuple[float, float]]) -> list[float]:
    """Compact visual + geometry descriptor for farthest-point diversity sampling."""
    with Image.open(img_path) as pil:
        rgb = pil.convert("RGB")
        w, h = rgb.size
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        x0 = max(0, int(min(xs)))
        y0 = max(0, int(min(ys)))
        x1 = min(w, max(x0 + 2, int(max(xs))))
        y1 = min(h, max(y0 + 2, int(max(ys))))
        crop = rgb.crop((x0, y0, x1, y1)).resize((6, 6), Image.BILINEAR)
        px = list(crop.getdata())

    # 6x6 RGB normalized + mean/std RGB + normalized bbox geometry (cx, cy, bw, bh, aspect)
    feat = [c / 255.0 for r, g, b in px for c in (r, g, b)]
    n = max(1, len(px))
    mr = sum(r for r, _, _ in px) / (255.0 * n)
    mg = sum(g for _, g, _ in px) / (255.0 * n)
    mb = sum(b for _, _, b in px) / (255.0 * n)
    cx = (x0 + x1) / (2.0 * max(1, w))
    cy = (y0 + y1) / (2.0 * max(1, h))
    bw = (x1 - x0) / float(max(1, w))
    bh = (y1 - y0) / float(max(1, h))
    aspect = min(3.0, bw / max(1e-3, bh)) / 3.0
    # Weight summary color & geometry slightly higher than individual 6x6 pixels
    feat.extend([mr * 2.5, mg * 2.5, mb * 2.5, cx * 2.0, cy * 2.0, bw * 2.5, bh * 2.5, aspect * 2.0])
    return feat


def l2_dist_sq(a: list[float], b: list[float]) -> float:
    return sum((x - y) * (x - y) for x, y in zip(a, b))


def farthest_point_select(
    candidates: list[dict[str, Any]],
    k: int,
    img_dir: Path,
) -> list[dict[str, Any]]:
    """Deterministic MaxMin diversity sampling over visual+geometry descriptors."""
    if len(candidates) <= k:
        return list(candidates)
    feats = [extract_visual_feature(img_dir / c["file_name"], c["anns"][0]["pts"]) for c in candidates]
    # Start from the candidate farthest from the mean feature vector
    dim = len(feats[0])
    mean_f = [sum(f[j] for f in feats) / len(feats) for j in range(dim)]
    first = max(range(len(feats)), key=lambda i: l2_dist_sq(feats[i], mean_f))
    chosen = [first]
    min_d = [l2_dist_sq(feats[i], feats[first]) for i in range(len(feats))]
    min_d[first] = -1.0

    while len(chosen) < k:
        nxt = max(range(len(feats)), key=lambda i: min_d[i])
        chosen.append(nxt)
        min_d[nxt] = -1.0
        fn = feats[nxt]
        for i in range(len(feats)):
            if min_d[i] >= 0.0:
                d = l2_dist_sq(feats[i], fn)
                if d < min_d[i]:
                    min_d[i] = d

    chosen_set = set(chosen)
    return [candidates[i] for i in range(len(candidates)) if i in chosen_set]


def build_dataset_items(
    ds_dir: Path,
    tag: str,
    json_name: str,
    vac_keys: set[str],
) -> tuple[str, Path, list[dict[str, Any]]]:
    coco = json.loads((ds_dir / "annotations" / json_name).read_text(encoding="utf-8"))
    cat_name = {int(c["id"]): c["name"] for c in coco["categories"]}
    anns_by_img: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for a in coco["annotations"]:
        anns_by_img[int(a["image_id"])].append(a)

    sub_name = "Train"
    img_dir = ds_dir / "images" / sub_name
    if not img_dir.is_dir():
        sub_name = "train"
        img_dir = ds_dir / "images" / sub_name

    items: list[dict[str, Any]] = []
    for im in sorted(coco["images"], key=lambda x: x["file_name"]):
        fn = im["file_name"]
        p = img_dir / fn
        if not p.is_file():
            continue
        w = float(im.get("width", 0) or 0)
        h = float(im.get("height", 0) or 0)
        if w <= 0 or h <= 0:
            with Image.open(p) as pil:
                w, h = float(pil.width), float(pil.height)

        parsed_anns: list[dict[str, Any]] = []
        for a in anns_by_img.get(int(im["id"]), []):
            cname = cat_name.get(int(a["category_id"]), "")
            if cname not in VALID_CATS:
                continue
            polys = []
            for seg in a.get("segmentation", []):
                if isinstance(seg, list) and len(seg) >= 6:
                    pts = [(float(seg[i]), float(seg[i + 1])) for i in range(0, len(seg) - 1, 2)]
                    polys.append(pts)
            if not polys:
                continue
            pts = max(polys, key=poly_area)
            pts = [(min(w, max(0.0, x)), min(h, max(0.0, y))) for x, y in pts]
            if poly_area(pts) < 16.0:
                continue
            vac_key = f"{tag}|{fn}|{int(a['id'])}"
            v2 = map_legacy_to_v21(cname, a.get("attributes"), is_vacuum=(vac_key in vac_keys))
            parsed_anns.append({"pts": pts, "v2": v2, "orig_ann_id": int(a["id"])})

        has_rare = any(
            x["v2"]["damage"]
            or x["v2"]["package_type"] in ("cylindrical", "mail", "irregular")
            or x["v2"]["material_type"] in ("foam", "vacuum", "paper", "other")
            for x in parsed_anns
        )
        has_bubble = any(x["v2"]["material_type"] == "bubble" for x in parsed_anns)
        items.append({
            "file_name": fn,
            "ts": parse_timestamp(fn),
            "width": w,
            "height": h,
            "anns": parsed_anns,
            "has_rare": has_rare,
            "has_bubble": has_bubble,
            "n_anns": len(parsed_anns),
        })
    return sub_name, img_dir, items


def prune_source(
    tag: str,
    img_dir: Path,
    items: list[dict[str, Any]],
    dt_2d: float,
    dt_3d: float,
    max_plain_box: int,
    max_plain_bag: int,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    stats: Counter[str] = Counter()

    if tag == "nc":
        for it in items:
            it["keep_reason"] = "nc_keep_all"
        stats["nc_keep_all"] = len(items)
        return list(items), dict(stats)

    kept_by_fn: dict[str, dict[str, Any]] = {}
    kept_ts: list[float] = []

    def add_item(it: dict[str, Any], reason: str) -> None:
        it["keep_reason"] = reason
        kept_by_fn[it["file_name"]] = it
        stats[reason] += 1
        if it["ts"] is not None:
            kept_ts.append(it["ts"])

    def too_close(ts: float | None, min_dt: float) -> bool:
        if ts is None:
            return False
        return any(abs(ts - kts) < min_dt for kts in kept_ts)

    if tag == "d3":
        # 1) Must-keep: all rare/damage + empty negatives
        for it in items:
            if it["has_rare"]:
                add_item(it, "rare_or_damage")
            elif it["n_anns"] == 0:
                add_item(it, "empty_neg")
        # 2) Routine dense frames: chronological burst dedupe (>= dt_3d from any kept frame)
        for it in items:
            if it["file_name"] in kept_by_fn:
                continue
            if too_close(it["ts"], dt_3d):
                stats["dropped_burst"] += 1
                continue
            add_item(it, "d3_deduped")
    else:
        # 2D induction stations: bs, aq, cx
        # 1) Must-keep: rare/damage, bubble, multi-package (>=2), empty negatives
        for it in items:
            if it["has_rare"]:
                add_item(it, "rare_or_damage")
            elif it["has_bubble"]:
                add_item(it, "2d_bubble")
            elif it["n_anns"] >= 2:
                add_item(it, "2d_multi")
            elif it["n_anns"] == 0:
                add_item(it, "empty_neg")

        # 2) Routine single-package frames: timestamp dedupe first, then visual diversity sampling
        plain_box_pool: list[dict[str, Any]] = []
        plain_bag_pool: list[dict[str, Any]] = []
        pool_ts_box: list[float] = []
        pool_ts_bag: list[float] = []

        for it in items:
            if it["file_name"] in kept_by_fn:
                continue
            ts = it["ts"]
            if too_close(ts, dt_2d):
                stats["dropped_burst"] += 1
                continue
            pkg = it["anns"][0]["v2"]["package_type"]
            if pkg == "box":
                if ts is not None and any(abs(ts - t) < dt_2d for t in pool_ts_box):
                    stats["dropped_burst"] += 1
                    continue
                plain_box_pool.append(it)
                if ts is not None:
                    pool_ts_box.append(ts)
            else:
                if ts is not None and any(abs(ts - t) < dt_2d for t in pool_ts_bag):
                    stats["dropped_burst"] += 1
                    continue
                plain_bag_pool.append(it)
                if ts is not None:
                    pool_ts_bag.append(ts)

        sel_box = farthest_point_select(plain_box_pool, max_plain_box, img_dir)
        sel_bag = farthest_point_select(plain_bag_pool, max_plain_bag, img_dir)
        stats["dropped_redundant_single"] += (len(plain_box_pool) - len(sel_box)) + (len(plain_bag_pool) - len(sel_bag))
        for it in sel_box:
            add_item(it, "2d_diverse_box")
        for it in sel_bag:
            add_item(it, "2d_diverse_bag")

    selected = sorted(kept_by_fn.values(), key=lambda x: x["file_name"])
    return selected, dict(stats)


def count_attrs(items: list[dict[str, Any]]) -> dict[str, Any]:
    pkg, mat, dmg, nr = Counter(), Counter(), 0, 0
    for it in items:
        for a in it["anns"]:
            v = a["v2"]
            pkg[v["package_type"]] += 1
            mat[v["material_type"]] += 1
            if v["damage"]:
                dmg += 1
            if v["needs_review"]:
                nr += 1
    return {"insts": sum(pkg.values()), "pkg": dict(pkg), "mat": dict(mat), "damage": dmg, "needs_review": nr}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-root", default="/home/oddeye/data/AI-Dataset/train")
    ap.add_argument("--share-prefix", default="AI-Dataset/train")
    ap.add_argument("--out-dir", default=str(ROOT / "data" / "cvat_pruned_5src"))
    ap.add_argument("--vacuum-json", default=str(ROOT / "data" / "stage2_5src" / "vacuum_ids.json"))
    ap.add_argument("--manifest", default=str(ROOT / "data" / "stage2_5src" / "manifest.jsonl"))
    ap.add_argument("--dt-2d", type=float, default=5.0, help="Min seconds between routine 2D singles")
    ap.add_argument("--dt-3d", type=float, default=3.5, help="Min seconds between routine d3 frames")
    ap.add_argument("--max-plain-box", type=int, default=50, help="Max diverse plain single-box frames per 2D station")
    ap.add_argument("--max-plain-bag", type=int, default=50, help="Max diverse plain single-bag frames per 2D station")
    ap.add_argument("--dry-run", action="store_true", help="Only compute pruning plan & report; do not touch CVAT")
    ap.add_argument("--replace", action="store_true", help="Delete existing tasks in CVAT Project #1 and upload pruned tasks")
    ap.add_argument("--cvat-url", default="http://127.0.0.1:8080")
    ap.add_argument("--user", default="admin")
    ap.add_argument("--password", default="admin1234")
    ap.add_argument("--project-id", type=int, default=1)
    ap.add_argument("--chunk-size", type=int, default=500)
    ap.add_argument("--image-quality", type=int, default=85)
    args = ap.parse_args()

    src_root = Path(args.src_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    vac_keys = load_vacuum_keys(Path(args.vacuum_json), Path(args.manifest))
    print(f"Loaded vacuum overrides: {len(vac_keys)}", flush=True)

    plan: list[dict[str, Any]] = []
    md_lines = [
        "# 5-Source Dataset Pruning Report (for CVAT Review)",
        "",
        f"- 2D 供包台策略：100% 保留稀缺/破损、气泡袋、多件图（≥2）与空图；常规单件先按 `{args.dt_2d}s` 去连拍，再按视觉多样性抽样每机位最多 `{args.max_plain_box}` 箱 + `{args.max_plain_bag}` 袋。",
        f"- 3D `d3` 策略：100% 保留全部稀缺/破损与空图；其余常规密集帧按 `{args.dt_3d}s` 去短间隔连拍。",
        "- 3D `nc-91` 策略：100% 保留。",
        "",
        "## Before vs After by Source",
        "| source | imgs (before→after) | Δ imgs | insts (before→after) | rare/dmg kept | bubble kept | 2D multi kept |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    tot_before_i, tot_after_i = 0, 0
    tot_before_a, tot_after_a = 0, 0
    all_before_items: list[dict[str, Any]] = []
    all_after_items: list[dict[str, Any]] = []

    for ds_name, tag, json_name, seg_size in SOURCES:
        sub_name, img_dir, items = build_dataset_items(src_root / ds_name, tag, json_name, vac_keys)
        selected, stats = prune_source(
            tag=tag,
            img_dir=img_dir,
            items=items,
            dt_2d=args.dt_2d,
            dt_3d=args.dt_3d,
            max_plain_box=args.max_plain_box,
            max_plain_bag=args.max_plain_bag,
        )
        cb = count_attrs(items)
        ca = count_attrs(selected)
        tot_before_i += len(items)
        tot_after_i += len(selected)
        tot_before_a += cb["insts"]
        tot_after_a += ca["insts"]
        all_before_items.extend(items)
        all_after_items.extend(selected)

        pct = 100.0 * (len(selected) - len(items)) / max(1, len(items))
        rare_b = sum(1 for x in items if x["has_rare"])
        rare_a = sum(1 for x in selected if x["has_rare"])
        bub_b = sum(1 for x in items if x["has_bubble"])
        bub_a = sum(1 for x in selected if x["has_bubble"])
        mul_b = sum(1 for x in items if x["n_anns"] >= 2)
        mul_a = sum(1 for x in selected if x["n_anns"] >= 2)

        md_lines.append(
            f"| `{ds_name}` (`{tag}`) | {len(items)} → **{len(selected)}** | {pct:+.1f}% | "
            f"{cb['insts']} → **{ca['insts']}** | {rare_a}/{rare_b} | {bub_a}/{bub_b} | {mul_a}/{mul_b} |"
        )
        print(
            f"[{ds_name}] imgs: {len(items)} -> {len(selected)} ({pct:+.1f}%) | "
            f"insts: {cb['insts']} -> {ca['insts']} | stats={stats}",
            flush=True,
        )
        plan.append({
            "ds_name": ds_name,
            "tag": tag,
            "sub_name": sub_name,
            "seg_size": seg_size,
            "before_imgs": len(items),
            "after_imgs": len(selected),
            "before_insts": cb["insts"],
            "after_insts": ca["insts"],
            "stats": stats,
            "selected": selected,
        })

    pct_tot = 100.0 * (tot_after_i - tot_before_i) / max(1, tot_before_i)
    md_lines.append(
        f"| **TOTAL** | {tot_before_i} → **{tot_after_i}** | **{pct_tot:+.1f}%** | "
        f"{tot_before_a} → **{tot_after_a}** | 100% | — | — |"
    )

    gb = count_attrs(all_before_items)
    ga = count_attrs(all_after_items)
    md_lines.extend([
        "",
        "## Attribute Retention Check (Total Instances)",
        "| attribute | class | before | after | retention |",
        "|---|---|---:|---:|---:|",
    ])
    for c in ("box", "bag", "mail", "cylindrical", "irregular"):
        b, a = gb["pkg"].get(c, 0), ga["pkg"].get(c, 0)
        r = f"{100.0*a/b:.1f}%" if b else "—"
        md_lines.append(f"| `package_type` | `{c}` | {b} | {a} | {r} |")
    for c in ("paper", "cardboard", "plastic", "bubble", "foam", "vacuum", "other"):
        b, a = gb["mat"].get(c, 0), ga["mat"].get(c, 0)
        r = f"{100.0*a/b:.1f}%" if b else "—"
        md_lines.append(f"| `material_type` | `{c}` | {b} | {a} | {r} |")
    md_lines.append(
        f"| `damage` | `true` | {gb['damage']} | {ga['damage']} | "
        f"{100.0*ga['damage']/max(1,gb['damage']):.1f}% |"
    )
    md_lines.append(
        f"| `needs_review` | `true` | {gb['needs_review']} | {ga['needs_review']} | "
        f"{100.0*ga['needs_review']/max(1,gb['needs_review']):.1f}% |"
    )

    # Save manifest & report
    sel_out = {
        p["ds_name"]: [
            {"file_name": x["file_name"], "keep_reason": x["keep_reason"], "n_anns": x["n_anns"]}
            for x in p["selected"]
        ]
        for p in plan
    }
    (out_dir / "selected_files.json").write_text(json.dumps(sel_out, ensure_ascii=False, indent=2), encoding="utf-8")
    report_txt = "\n".join(md_lines) + "\n"
    (out_dir / "prune_report.md").write_text(report_txt, encoding="utf-8")
    print(f"\nSaved pruning plan -> {out_dir / 'selected_files.json'}")
    print(f"Saved report       -> {out_dir / 'prune_report.md'}\n")
    print(report_txt)

    if args.dry_run or not args.replace:
        return

    # Replace tasks in CVAT Project #1
    headers = cvat_login(args.cvat_url, args.user, args.password)
    _, lbl_resp = api_req(args.cvat_url, "GET", f"/api/labels?project_id={args.project_id}", headers)
    pkg_lbl = [l for l in lbl_resp["results"] if l["name"] == "package"][0]
    label_id = int(pkg_lbl["id"])
    spec_id = {a["name"]: int(a["id"]) for a in pkg_lbl["attributes"]}

    _, old_tasks = api_req(args.cvat_url, "GET", f"/api/tasks?project_id={args.project_id}&page_size=200", headers)
    for t in sorted(old_tasks["results"], key=lambda x: int(x["id"])):
        tid = int(t["id"])
        print(f"Deleting old Task #{tid} ({t['name']}, size={t['size']})...", flush=True)
        api_req(args.cvat_url, "DELETE", f"/api/tasks/{tid}", headers)

    created_summary = []
    for p in plan:
        ds_name = p["ds_name"]
        sub_name = p["sub_name"]
        seg_size = p["seg_size"]
        selected = p["selected"]
        server_files = [f"{args.share_prefix}/{ds_name}/images/{sub_name}/{x['file_name']}" for x in selected]
        by_fn = {x["file_name"]: x for x in selected}

        _, task_obj = api_req(
            args.cvat_url,
            "POST",
            "/api/tasks",
            headers,
            {
                "name": ds_name,
                "project_id": args.project_id,
                "subset": "Train",
                "segment_size": seg_size,
            },
        )
        tid = int(task_obj["id"])
        _, data_resp = api_req(
            args.cvat_url,
            "POST",
            f"/api/tasks/{tid}/data",
            headers,
            {
                "server_files": server_files,
                "image_quality": args.image_quality,
                "use_zip_chunks": True,
                "use_cache": True,
                "sorting_method": "predefined",
            },
        )
        if data_resp.get("rq_id"):
            wait_request(args.cvat_url, headers, data_resp["rq_id"])

        _, meta = api_req(args.cvat_url, "GET", f"/api/tasks/{tid}/data/meta", headers)
        frames = meta["frames"]
        assert len(frames) == len(server_files), f"Frame mismatch: {len(frames)} vs {len(server_files)}"

        shapes_payload: list[dict[str, Any]] = []
        for fidx, finfo in enumerate(frames):
            fn = Path(finfo["name"]).name
            item = by_fn[fn]
            for a in item["anns"]:
                flat_pts = [round(v, 2) for pt in a["pts"] for v in pt]
                v2 = a["v2"]
                shapes_payload.append({
                    "type": "polygon",
                    "occluded": False,
                    "outside": False,
                    "z_order": 0,
                    "rotation": 0.0,
                    "points": flat_pts,
                    "frame": fidx,
                    "label_id": label_id,
                    "group": 0,
                    "source": "manual",
                    "attributes": [
                        {"spec_id": spec_id["package_type"], "value": v2["package_type"]},
                        {"spec_id": spec_id["material_type"], "value": v2["material_type"]},
                        {"spec_id": spec_id["damage"], "value": "true" if v2["damage"] else "false"},
                        {"spec_id": spec_id["needs_review"], "value": "true" if v2["needs_review"] else "false"},
                    ],
                })

        for i in range(0, len(shapes_payload), args.chunk_size):
            chunk = shapes_payload[i : i + args.chunk_size]
            api_req(
                args.cvat_url,
                "PATCH",
                f"/api/tasks/{tid}/annotations?action=create",
                headers,
                {"shapes": chunk, "tracks": [], "tags": []},
            )

        _, ann_check = api_req(args.cvat_url, "GET", f"/api/tasks/{tid}/annotations", headers)
        _, jobs_check = api_req(args.cvat_url, "GET", f"/api/jobs?task_id={tid}&page_size=200", headers)
        n_saved = len(ann_check["shapes"])
        n_jobs = int(jobs_check["count"])
        assert n_saved == len(shapes_payload), f"Saved {n_saved} != sent {len(shapes_payload)}"
        print(f"  Created Task #{tid} [{ds_name}]: {len(frames)} frames, {n_jobs} jobs, {n_saved} polygons", flush=True)
        created_summary.append((tid, ds_name, len(frames), n_jobs, n_saved))

    print("\n=== CVAT REPLACEMENT COMPLETE ===")
    for tid, nm, nf, nj, ns in created_summary:
        print(f"  Task #{tid:2d} | {nm:<24} | {nf:4d} frames | {nj:2d} jobs | {ns:4d} polygons")


if __name__ == "__main__":
    main()
