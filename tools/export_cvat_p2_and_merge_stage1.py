"""Export accepted tasks from CVAT Project #2 (`stage1-25x100`) and merge them
with the human-reviewed 5-source dataset (`data/stage1_5src_cvat_roi`) into a
deduplicated Stage 1 dataset (`data/stage1_accepted_merged_roi`).

Outputs:
  - data/cvat_p2_accepted/cvat_p2_accepted_snapshot.json
  - data/stage1_p2_accepted_roi/
  - data/stage1_accepted_merged_roi/

Usage:
  python3 tools/export_cvat_p2_and_merge_stage1.py
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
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


def norm_orig(fname: str) -> str:
    """Normalize original source filename to catch exact duplicates across prefixes."""
    s = Path(fname).name
    if "_" in s:
        s = s.split("_", 1)[1]
    return re.sub(r"[-_:]", "", s).lower()


def link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def reset_yolo_dir(out_dir: Path) -> None:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    for sp in ("train", "val"):
        (out_dir / "images" / sp).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / sp).mkdir(parents=True, exist_ok=True)


def write_data_yaml(out_dir: Path) -> None:
    text = (
        f"path: {out_dir.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "nc: 1\n"
        "names:\n"
        "  0: package\n"
    )
    (out_dir / "data.yaml").write_text(text, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cvat-url", default="http://127.0.0.1:8080")
    ap.add_argument("--user", default="admin")
    ap.add_argument("--password", default="admin1234")
    ap.add_argument("--project-id", type=int, default=2)
    ap.add_argument("--p2-base-dir", default=str(ROOT / "data" / "stage1_25x100_roi"))
    ap.add_argument("--snap-dir", default=str(ROOT / "data" / "cvat_p2_accepted"))
    ap.add_argument("--p2-out-dir", default=str(ROOT / "data" / "stage1_p2_accepted_roi"))
    ap.add_argument("--fine-dir", default=str(ROOT / "data" / "stage1_5src_cvat_roi"))
    ap.add_argument("--merged-dir", default=str(ROOT / "data" / "stage1_accepted_merged_roi"))
    args = ap.parse_args()

    headers = cvat_login(args.cvat_url, args.user, args.password)
    tasks = sorted(
        api_get(args.cvat_url, f"/api/tasks?project_id={args.project_id}&page_size=200", headers)["results"],
        key=lambda t: int(t["id"]),
    )
    jobs = api_get(args.cvat_url, f"/api/jobs?project_id={args.project_id}&page_size=200", headers)["results"]
    jobs_by_task: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for j in jobs:
        jobs_by_task[int(j["task_id"])].append(j)

    accepted_tasks = []
    rejected_tasks = []
    for t in tasks:
        tid = int(t["id"])
        js = jobs_by_task.get(tid, [])
        if js and all(j.get("stage") == "acceptance" and j.get("state") == "completed" for j in js):
            accepted_tasks.append(t)
        else:
            rejected_tasks.append((t, [(j.get("stage"), j.get("state")) for j in js]))

    print(f"CVAT Project #{args.project_id}: {len(accepted_tasks)} accepted tasks, {len(rejected_tasks)} non-accepted tasks")

    # 1. Export accepted tasks from CVAT Project #2
    p2_base = Path(args.p2_base_dir)
    p2_out = Path(args.p2_out_dir)
    snap_dir = Path(args.snap_dir)
    snap_dir.mkdir(parents=True, exist_ok=True)
    reset_yolo_dir(p2_out)

    snapshot: dict[str, Any] = {
        "project_id": args.project_id,
        "accepted_task_count": len(accepted_tasks),
        "rejected_tasks": [{"id": t["id"], "name": t["name"], "jobs": js} for t, js in rejected_tasks],
        "tasks": [],
    }

    p2_rows: list[dict[str, Any]] = []
    p2_task_stats: list[tuple[int, str, int, int, int, int]] = []
    dropped_tiny = 0

    for t in accepted_tasks:
        tid = int(t["id"])
        tname = t["name"]
        meta = api_get(args.cvat_url, f"/api/tasks/{tid}/data/meta", headers)
        ann = api_get(args.cvat_url, f"/api/tasks/{tid}/annotations", headers)
        snapshot["tasks"].append({"task": t, "meta": meta, "annotations": ann})

        shapes_by_frame: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for sh in ann["shapes"]:
            if sh["type"] == "polygon":
                shapes_by_frame[int(sh["frame"])].append(sh)

        t_tr = t_va = t_inst = t_empty = 0
        for fidx, finfo in enumerate(meta["frames"]):
            raw_name = finfo["name"].replace("\\", "/").lstrip("/")
            # Expect yolo-seg-attr-data/stage1_25x100_roi/images/{train,val}/xxx.jpg
            if "stage1_25x100_roi/" in raw_name:
                rel = raw_name.split("stage1_25x100_roi/", 1)[1]
            else:
                raise RuntimeError(f"Unexpected CVAT frame path: {raw_name}")
            src_img = p2_base / rel
            assert src_img.is_file(), f"Missing image: {src_img}"

            sp = "val" if "/val/" in f"/{rel}" else "train"
            w, h = float(finfo["width"]), float(finfo["height"])
            dst_img = p2_out / "images" / sp / src_img.name
            dst_lbl = p2_out / "labels" / sp / f"{src_img.stem}.txt"
            link_or_copy(src_img, dst_img)

            lbl_lines: list[str] = []
            for sh in shapes_by_frame.get(fidx, []):
                raw_pts = sh["points"]
                if len(raw_pts) < 6:
                    dropped_tiny += 1
                    continue
                pts = [
                    (min(w, max(0.0, float(raw_pts[i]))), min(h, max(0.0, float(raw_pts[i + 1]))))
                    for i in range(0, len(raw_pts) - 1, 2)
                ]
                if poly_area(pts) < 16.0:
                    dropped_tiny += 1
                    continue
                coords = " ".join(f"{x / w:.6f} {y / h:.6f}" for x, y in pts)
                lbl_lines.append(f"0 {coords}")

            dst_lbl.write_text("\n".join(lbl_lines) + ("\n" if lbl_lines else ""), encoding="utf-8")
            if sp == "train":
                t_tr += 1
            else:
                t_va += 1
            t_inst += len(lbl_lines)
            if not lbl_lines:
                t_empty += 1
            p2_rows.append({
                "origin": "cvat_p2_accepted",
                "task_id": tid,
                "task_name": tname,
                "split": sp,
                "file_name": src_img.name,
                "width": int(w),
                "height": int(h),
                "n_instances": len(lbl_lines),
            })
        p2_task_stats.append((tid, tname, t_tr, t_va, t_inst, t_empty))

    snap_p = snap_dir / "cvat_p2_accepted_snapshot.json"
    snap_p.write_text(json.dumps(snapshot, ensure_ascii=False), encoding="utf-8")
    write_data_yaml(p2_out)
    print(f"Saved CVAT Project #2 snapshot -> {snap_p} ({snap_p.stat().st_size / 1e6:.2f} MB)")

    # 2. Merge fine-labeled (stage1_5src_cvat_roi) + accepted Project #2 (stage1_p2_accepted_roi)
    fine_dir = Path(args.fine_dir)
    merged_dir = Path(args.merged_dir)
    reset_yolo_dir(merged_dir)

    seen_norm: set[str] = set()
    merged_rows: list[dict[str, Any]] = []
    src_img_cnt: dict[str, Counter[str]] = defaultdict(Counter)
    src_inst_cnt: dict[str, Counter[str]] = defaultdict(Counter)
    src_empty_cnt: dict[str, Counter[str]] = defaultdict(Counter)
    dropped_dup_by_src: Counter[str] = Counter()

    def add_dataset(src_dir: Path, origin: str, dedupe: bool) -> None:
        for sp in ("train", "val"):
            for img_p in sorted((src_dir / "images" / sp).glob("*.jpg")):
                nk = norm_orig(img_p.name)
                tag = img_p.stem.split("_", 1)[0]
                if dedupe and nk in seen_norm:
                    dropped_dup_by_src[tag] += 1
                    continue
                seen_norm.add(nk)

                lbl_p = src_dir / "labels" / sp / f"{img_p.stem}.txt"
                dst_img = merged_dir / "images" / sp / img_p.name
                dst_lbl = merged_dir / "labels" / sp / f"{img_p.stem}.txt"
                assert not dst_img.exists(), f"Filename collision: {dst_img.name}"
                link_or_copy(img_p, dst_img)
                if lbl_p.is_file():
                    link_or_copy(lbl_p, dst_lbl)
                    n_inst = sum(1 for l in lbl_p.read_text(encoding="utf-8").splitlines() if l.strip())
                else:
                    dst_lbl.write_text("", encoding="utf-8")
                    n_inst = 0

                src_img_cnt[tag][sp] += 1
                src_inst_cnt[tag][sp] += n_inst
                if n_inst == 0:
                    src_empty_cnt[tag][sp] += 1
                merged_rows.append({
                    "origin": origin,
                    "source": tag,
                    "split": sp,
                    "file_name": img_p.name,
                    "n_instances": n_inst,
                })

    # Priority 1: 100% of fine-labeled 5-source dataset
    add_dataset(fine_dir, "fine_5src_cvat", dedupe=False)
    # Priority 2: non-overlapping images from CVAT Project #2 accepted tasks
    add_dataset(p2_out, "cvat_p2_accepted", dedupe=True)

    # Strict zero-leakage check across train vs val
    tr_norms = {norm_orig(p.name) for p in (merged_dir / "images" / "train").glob("*.jpg")}
    va_norms = {norm_orig(p.name) for p in (merged_dir / "images" / "val").glob("*.jpg")}
    overlap = tr_norms & va_norms
    assert not overlap, f"Train/val leakage detected: {len(overlap)} images!"

    write_data_yaml(merged_dir)

    with (merged_dir / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        w_csv = csv.DictWriter(f, fieldnames=["origin", "source", "split", "file_name", "n_instances"])
        w_csv.writeheader()
        w_csv.writerows(merged_rows)

    tot_tr_i = sum(c["train"] for c in src_img_cnt.values())
    tot_va_i = sum(c["val"] for c in src_img_cnt.values())
    tot_tr_a = sum(c["train"] for c in src_inst_cnt.values())
    tot_va_a = sum(c["val"] for c in src_inst_cnt.values())
    tot_tr_e = sum(c["train"] for c in src_empty_cnt.values())
    tot_va_e = sum(c["val"] for c in src_empty_cnt.values())
    tot_dup = sum(dropped_dup_by_src.values())

    lines = [
        "# Stage 1 Accepted + Fine-Labeled Merged Dataset (`stage1_accepted_merged_roi`)",
        "",
        f"- Fine-labeled source (`stage1_5src_cvat_roi`): **905** images (kept 100%)",
        f"- CVAT Project #2 accepted tasks: **{len(accepted_tasks)}** tasks (**{len(p2_rows)}** raw images, **{tot_dup}** exact duplicates dropped in favor of fine-labeled copy)",
        f"- CVAT Project #2 rejected/excluded tasks: **{len(rejected_tasks)}** (" + ", ".join(t["name"] for t, _ in rejected_tasks) + ")",
        f"- Merged total: **{tot_tr_i + tot_va_i}** images (train: **{tot_tr_i}** [{tot_tr_e} empty], val: **{tot_va_i}** [{tot_va_e} empty]), **{tot_tr_a + tot_va_a}** polygons (train: **{tot_tr_a}**, val: **{tot_va_a}**)",
        f"- Dropped tiny polygons (<16px²): **{dropped_tiny}** | Train/val normalized-name overlap: **0**",
        "",
        "## Per-Source Breakdown",
        "| source | train imgs | val imgs | total imgs | train insts | val insts | total insts | dup dropped |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for tag in sorted(src_img_cnt):
        ti, vi = src_img_cnt[tag]["train"], src_img_cnt[tag]["val"]
        ta, va = src_inst_cnt[tag]["train"], src_inst_cnt[tag]["val"]
        dd = dropped_dup_by_src[tag]
        lines.append(f"| `{tag}` | {ti} | {vi} | {ti + vi} | {ta} | {va} | {ta + va} | {dd} |")
    lines.append(f"| **TOTAL** | **{tot_tr_i}** | **{tot_va_i}** | **{tot_tr_i + tot_va_i}** | **{tot_tr_a}** | **{tot_va_a}** | **{tot_tr_a + tot_va_a}** | **{tot_dup}** |")

    summary_md = "\n".join(lines) + "\n"
    (merged_dir / "summary.md").write_text(summary_md, encoding="utf-8")
    print(summary_md)


if __name__ == "__main__":
    main()
