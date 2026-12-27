"""Export reviewed CVAT jobs into a stratified image-level Stage-2 gold dataset.

Example:
  .\\.env\\python.exe tools\\export_cvat_stage2.py --jobs 1 2 7 --out-dir data\\v2_stage2_gold
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from cvat_io import MATERIAL_TYPES, PACKAGE_TYPES, parse_bool, poly_area  # noqa: E402

BINARY_ATTRS = ("occluded", "damage", "deformed")


def cvat_login(base_url: str, user: str, password: str) -> dict[str, str]:
    req = urllib.request.Request(
        f"{base_url}/api/auth/login",
        data=json.dumps({"username": user, "password": password}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req) as resp:
        token = json.loads(resp.read().decode("utf-8"))["key"]
    return {"Authorization": f"Token {token}"}


def cvat_get(base_url: str, path: str, headers: dict[str, str]) -> Any:
    req = urllib.request.Request(f"{base_url}{path}", headers=headers)
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read().decode("utf-8"))


def instance_labels(attrs: dict[str, Any]) -> list[str]:
    keys = [f"pkg:{attrs['package_type']}", f"mat:{attrs['material_type']}"]
    for bk in BINARY_ATTRS:
        if attrs[bk]:
            keys.append(f"bin:{bk}")
    return keys


def stratified_split_source(
    img_keys: list[str],
    img_label_counts: dict[str, Counter[str]],
    val_ratio: float,
    rng: random.Random,
) -> set[str]:
    """Greedy multi-label image-level stratification within one source."""
    n_total_imgs = len(img_keys)
    n_val = max(1, round(n_total_imgs * val_ratio)) if n_total_imgs >= 2 else 0
    if n_val == 0:
        return set()

    total_lbl: Counter[str] = Counter()
    lbl_img_freq: Counter[str] = Counter()
    for ik in img_keys:
        for k, v in img_label_counts[ik].items():
            total_lbl[k] += v
            if v > 0:
                lbl_img_freq[k] += 1

    # Prioritize rare labels so classes with >=2 images appear in both train and val.
    rare_keys = [k for k, f in lbl_img_freq.items() if 2 <= f <= 20]
    target: dict[str, float] = {}
    weights: dict[str, float] = {}
    for k, tot in total_lbl.items():
        if lbl_img_freq[k] >= 2:
            target[k] = max(1.0, tot * val_ratio) if k in rare_keys else tot * val_ratio
            weights[k] = 1.0 / max(1.0, float(tot))
        else:
            # Singleton image label: keep in train so model sees it.
            target[k] = 0.0
            weights[k] = 0.5

    def loss_fn(val_cnt: Counter[str], label_imgs_in_val: Counter[str]) -> float:
        score = 0.0
        for k, tgt in target.items():
            cur = float(val_cnt[k])
            diff = cur - tgt
            score += weights[k] * (diff * diff)
            # Heavy penalty if putting ALL images of a >=2-image label into val
            if lbl_img_freq[k] >= 2 and label_imgs_in_val[k] >= lbl_img_freq[k]:
                score += 100.0
            # Penalty if a rare >=2-image label has 0 images in val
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
        best_score = float("inf")
        for ik in order:
            if ik not in remaining:
                continue
            cand_cnt = val_cnt + img_label_counts[ik]
            cand_freq = val_img_freq.copy()
            for k, v in img_label_counts[ik].items():
                if v > 0:
                    cand_freq[k] += 1
            s = loss_fn(cand_cnt, cand_freq)
            # Mild tie-breaker toward average-sized images
            if s < best_score - 1e-12:
                best_score = s
                best_ik = ik
        assert best_ik is not None
        val_set.add(best_ik)
        remaining.remove(best_ik)
        val_cnt.update(img_label_counts[best_ik])
        for k, v in img_label_counts[best_ik].items():
            if v > 0:
                val_img_freq[k] += 1

    return val_set


def format_summary_md(records: list[dict[str, Any]], jobs_meta: list[dict[str, Any]]) -> str:
    lines = [
        "# Stage 2 Gold Dataset Split Summary",
        "",
        "Exported from live CVAT jobs: "
        + ", ".join(f"Job #{m['job_id']} (`{m['source']}`, frames {m['start_frame']}..{m['stop_frame']})" for m in jobs_meta),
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
        lines.append(f"| `{src}` | {tr_imgs} | {va_imgs} | {tr_imgs + va_imgs} | {len(tr)} | {len(va)} | {len(sub)} |")

    lines.append("")
    lines.append("## Attribute Counts (Train vs Val)")
    lines.append("")
    lines.append("### `package_type`")
    lines.append("| class | train | val | total |")
    lines.append("|---|---:|---:|---:|")
    for cls in PACKAGE_TYPES:
        tr_n = sum(1 for r in records if r["split"] == "train" and r["attributes"]["package_type"] == cls)
        va_n = sum(1 for r in records if r["split"] == "val" and r["attributes"]["package_type"] == cls)
        lines.append(f"| `{cls}` | {tr_n} | {va_n} | {tr_n + va_n} |")

    lines.append("")
    lines.append("### `material_type`")
    lines.append("| class | train | val | total |")
    lines.append("|---|---:|---:|---:|")
    for cls in MATERIAL_TYPES:
        tr_n = sum(1 for r in records if r["split"] == "train" and r["attributes"]["material_type"] == cls)
        va_n = sum(1 for r in records if r["split"] == "val" and r["attributes"]["material_type"] == cls)
        lines.append(f"| `{cls}` | {tr_n} | {va_n} | {tr_n + va_n} |")

    lines.append("")
    lines.append("### Binary attributes (`true` count)")
    lines.append("| attr | train pos | val pos | total pos | pos rate |")
    lines.append("|---|---:|---:|---:|---:|")
    for bk in BINARY_ATTRS:
        tr_n = sum(1 for r in records if r["split"] == "train" and r["attributes"][bk])
        va_n = sum(1 for r in records if r["split"] == "val" and r["attributes"][bk])
        tot = tr_n + va_n
        rate = 100.0 * tot / max(1, len(records))
        lines.append(f"| `{bk}` | {tr_n} | {va_n} | {tot} | {rate:.2f}% |")

    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cvat-url", default="http://localhost:8080")
    ap.add_argument("--user", default="admin")
    ap.add_argument("--password", default="admin")
    ap.add_argument("--jobs", nargs="+", type=int, default=[1, 2, 7])
    ap.add_argument("--out-dir", default=str(ROOT / "data" / "v2_stage2_gold"))
    ap.add_argument("--snapshot-path", default=str(ROOT / "data" / "cvat_snapshots" / "reviewed_jobs_1_2_7.json"))
    ap.add_argument("--val-ratio", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    headers = cvat_login(args.cvat_url, args.user, args.password)
    labels_resp = cvat_get(args.cvat_url, "/api/labels?project_id=1", headers)
    pkg_label = labels_resp["results"][0]
    spec_names = {a["id"]: a["name"] for a in pkg_label["attributes"]}

    task_cache: dict[int, dict[str, Any]] = {}
    records: list[dict[str, Any]] = []
    snapshot_jobs: list[dict[str, Any]] = []
    jobs_meta: list[dict[str, Any]] = []

    for jid in args.jobs:
        job = cvat_get(args.cvat_url, f"/api/jobs/{jid}", headers)
        tid = int(job["task_id"])
        if tid not in task_cache:
            task_cache[tid] = {
                "task": cvat_get(args.cvat_url, f"/api/tasks/{tid}", headers),
                "meta": cvat_get(args.cvat_url, f"/api/tasks/{tid}/data/meta", headers),
                "annotations": cvat_get(args.cvat_url, f"/api/tasks/{tid}/annotations", headers),
            }
        tc = task_cache[tid]
        src = tc["task"]["name"]
        f0, f1 = int(job["start_frame"]), int(job["stop_frame"])
        frames = tc["meta"]["frames"]
        shapes = [sh for sh in tc["annotations"]["shapes"] if f0 <= int(sh["frame"]) <= f1]

        snapshot_jobs.append({
            "job": job,
            "task_name": src,
            "frames": {str(i): frames[i] for i in range(f0, f1 + 1)},
            "shapes": shapes,
        })
        jobs_meta.append({"job_id": jid, "source": src, "task_id": tid, "start_frame": f0, "stop_frame": f1, "shapes": len(shapes)})

        for sh in shapes:
            if sh["type"] != "polygon":
                continue
            fidx = int(sh["frame"])
            finfo = frames[fidx]
            rel_img_path = finfo["name"].replace("\\", "/")
            abs_img_path = ROOT / rel_img_path
            if not abs_img_path.is_file():
                raise FileNotFoundError(f"Image not found on disk: {abs_img_path} (job {jid}, frame {fidx})")
            w, h = int(finfo["width"]), int(finfo["height"])

            pts = np.asarray(sh["points"], dtype=np.float64).reshape(-1, 2)
            pts[:, 0] = pts[:, 0].clip(0.0, float(w))
            pts[:, 1] = pts[:, 1].clip(0.0, float(h))
            area = poly_area(pts)
            x0, y0 = pts.min(axis=0)
            x1, y1 = pts.max(axis=0)
            bbox = [round(float(x0), 2), round(float(y0), 2), round(float(x1 - x0), 2), round(float(y1 - y0), 2)]

            raw_map: dict[str, str] = {}
            for a in sh["attributes"]:
                sname = spec_names.get(int(a["spec_id"]))
                if sname is not None:
                    raw_map[sname] = str(a["value"]).strip()

            pt = raw_map.get("package_type", "")
            mt = raw_map.get("material_type", "")
            if pt not in PACKAGE_TYPES:
                raise ValueError(f"Invalid package_type={pt!r} in job {jid} shape {sh['id']}")
            if mt not in MATERIAL_TYPES:
                raise ValueError(f"Invalid material_type={mt!r} in job {jid} shape {sh['id']}")

            attrs = {
                "package_type": pt,
                "material_type": mt,
                "occluded": bool(sh.get("occluded", False)),
                "damage": parse_bool(raw_map.get("damage", "false")),
                "deformed": parse_bool(raw_map.get("deformed", "false")),
            }
            records.append({
                "id": int(sh["id"]),
                "source": src,
                "job_id": jid,
                "frame": fidx,
                "image_path": rel_img_path,
                "width": w,
                "height": h,
                "polygon": pts.round(2).tolist(),
                "bbox": bbox,
                "area": round(area, 2),
                "attributes": attrs,
            })

    # Save snapshot
    snap_p = Path(args.snapshot_path)
    snap_p.parent.mkdir(parents=True, exist_ok=True)
    snap_p.write_text(
        json.dumps({"labels": pkg_label, "jobs": snapshot_jobs}, ensure_ascii=False),
        encoding="utf-8",
    )

    # Image-level stratified split per source
    rng = random.Random(args.seed)
    by_src: dict[str, dict[str, Counter[str]]] = defaultdict(lambda: defaultdict(Counter))
    for r in records:
        ik = r["image_path"]
        for k in instance_labels(r["attributes"]):
            by_src[r["source"]][ik][k] += 1

    val_images: set[str] = set()
    for src in sorted(by_src.keys()):
        img_keys = sorted(by_src[src].keys())
        src_val = stratified_split_source(img_keys, by_src[src], args.val_ratio, rng)
        val_images.update(src_val)

    train_imgs = set()
    for r in records:
        if r["image_path"] in val_images:
            r["split"] = "val"
        else:
            r["split"] = "train"
            train_imgs.add(r["image_path"])

    overlap = train_imgs & val_images
    assert not overlap, f"Image leakage detected: {overlap}"

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_p = out_dir / "manifest.jsonl"
    with manifest_p.open("w", encoding="utf-8") as fout:
        for r in records:
            fout.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary_md = format_summary_md(records, jobs_meta)
    summary_p = out_dir / "split_summary.md"
    summary_p.write_text(summary_md, encoding="utf-8")

    print(f"Snapshot saved -> {snap_p}")
    print(f"Exported {len(records)} instances across {len(train_imgs) + len(val_images)} images "
          f"(train={len(train_imgs)} imgs, val={len(val_images)} imgs, overlap=0)")
    print(f"  manifest.jsonl   -> {manifest_p}")
    print(f"  split_summary.md -> {summary_p}")
    print("\n" + summary_md)


if __name__ == "__main__":
    main()
