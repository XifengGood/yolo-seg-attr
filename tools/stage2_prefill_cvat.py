"""Active-learning loop: prefill unreviewed CVAT jobs with Stage 2 RGBM predictions.

Subcommands:
  pull  : Snapshot unreviewed CVAT jobs (state=new, stage=annotation) and protected hashes.
  infer : Run Stage 2 v1 batched RGBM inference + prior-aware fusion + triage.
  push  : Patch only attribute values back to CVAT and verify protected jobs are untouched.

Example:
  .\\.env\\python.exe tools\\stage2_prefill_cvat.py pull
  .\\.env\\python.exe tools\\stage2_prefill_cvat.py infer
  .\\.env\\python.exe tools\\stage2_prefill_cvat.py push
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
TOOLS_DIR = ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from cvat_io import format_bool, parse_bool  # noqa: E402
from src.stage2.crop import extract_rgbm_crop, imread_rgb_unicode  # noqa: E402
from src.stage2.model import Stage2AttrNet  # noqa: E402
from src.stage2.schema import BINARY_ATTRS, MATERIAL_TYPES, PACKAGE_TYPES  # noqa: E402

RARE_PKG = frozenset({"mail", "cylindrical", "irregular"})
RARE_MAT = frozenset({"paper", "foam", "vacuum", "other"})
ATTR_ORDER = ("package_type", "material_type", "damage", "deformed", "needs_review")


# ---------------------------------------------------------------------------
# CVAT API helpers
# ---------------------------------------------------------------------------
def cvat_login(base_url: str, user: str, password: str) -> dict[str, str]:
    req = urllib.request.Request(
        f"{base_url}/api/auth/login",
        data=json.dumps({"username": user, "password": password}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req) as resp:
        token = json.loads(resp.read().decode("utf-8"))["key"]
    return {"Authorization": f"Token {token}", "Content-Type": "application/json"}


def cvat_get(base_url: str, path: str, headers: dict[str, str]) -> Any:
    req = urllib.request.Request(f"{base_url}{path}", headers=headers)
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read().decode("utf-8"))


def cvat_patch(base_url: str, path: str, headers: dict[str, str], payload: dict[str, Any]) -> tuple[int, str]:
    req = urllib.request.Request(
        f"{base_url}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="PATCH",
    )
    try:
        with urllib.request.urlopen(req) as resp:
            return resp.status, resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8")


def hash_job_shapes(shapes: list[dict[str, Any]]) -> str:
    """Deterministic SHA-256 hash of shapes belonging to a job."""
    canonical = sorted(
        (
            {
                "id": int(s["id"]),
                "frame": int(s["frame"]),
                "label_id": int(s["label_id"]),
                "occluded": bool(s.get("occluded", False)),
                "points": [round(float(x), 4) for x in s["points"]],
                "attributes": sorted(
                    ((int(a["spec_id"]), str(a["value"])) for a in s.get("attributes", [])),
                    key=lambda kv: kv[0],
                ),
            }
            for s in shapes
        ),
        key=lambda d: d["id"],
    )
    raw = json.dumps(canonical, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


# ---------------------------------------------------------------------------
# Subcommand: pull
# ---------------------------------------------------------------------------
def cmd_pull(args: argparse.Namespace) -> None:
    skip_jobs = set(int(j) for j in args.skip_jobs)
    headers = cvat_login(args.cvat_url, args.user, args.password)

    labels_resp = cvat_get(args.cvat_url, "/api/labels?project_id=1", headers)
    pkg_label = labels_resp["results"][0]
    spec_names = {str(a["id"]): a["name"] for a in pkg_label["attributes"]}
    name_to_spec = {a["name"]: int(a["id"]) for a in pkg_label["attributes"]}

    jobs_resp = cvat_get(args.cvat_url, "/api/jobs?page_size=200", headers)
    all_jobs = sorted(jobs_resp["results"], key=lambda j: int(j["id"]))

    task_cache: dict[int, dict[str, Any]] = {}
    for j in all_jobs:
        tid = int(j["task_id"])
        if tid not in task_cache:
            task_cache[tid] = {
                "task": cvat_get(args.cvat_url, f"/api/tasks/{tid}", headers),
                "meta": cvat_get(args.cvat_url, f"/api/tasks/{tid}/data/meta", headers),
                "annotations": cvat_get(args.cvat_url, f"/api/tasks/{tid}/annotations", headers),
            }

    protected_jobs: list[dict[str, Any]] = []
    protected_hashes: dict[str, str] = {}
    target_jobs: list[dict[str, Any]] = []
    shapes_out: list[dict[str, Any]] = []

    for j in all_jobs:
        jid = int(j["id"])
        tid = int(j["task_id"])
        f0, f1 = int(j["start_frame"]), int(j["stop_frame"])
        tc = task_cache[tid]
        src = tc["task"]["name"]
        job_shapes = [sh for sh in tc["annotations"]["shapes"] if f0 <= int(sh["frame"]) <= f1]

        if jid in skip_jobs:
            protected_jobs.append({"job_id": jid, "task_id": tid, "source": src, "start_frame": f0, "stop_frame": f1, "n_shapes": len(job_shapes)})
            protected_hashes[str(jid)] = hash_job_shapes(job_shapes)
            continue

        if j["state"] != "new" or j["stage"] != "annotation":
            raise RuntimeError(
                f"Refusing to overwrite non-new job #{jid} ({src} frames {f0}..{f1}): "
                f"state={j['state']!r}, stage={j['stage']!r}"
            )

        target_jobs.append({"job_id": jid, "task_id": tid, "source": src, "start_frame": f0, "stop_frame": f1, "n_shapes": len(job_shapes)})
        frames = tc["meta"]["frames"]
        for sh in job_shapes:
            if sh["type"] != "polygon":
                continue
            fidx = int(sh["frame"])
            finfo = frames[fidx]
            rel_img = finfo["name"].replace("\\", "/")
            raw_map = {spec_names[str(a["spec_id"])]: str(a["value"]).strip() for a in sh["attributes"] if str(a["spec_id"]) in spec_names}
            old_attrs = {
                "package_type": raw_map["package_type"],
                "material_type": raw_map["material_type"],
                "occluded": bool(sh.get("occluded", False)),
                "damage": parse_bool(raw_map.get("damage", "false")),
                "deformed": parse_bool(raw_map.get("deformed", "false")),
                "needs_review": parse_bool(raw_map.get("needs_review", "true")),
            }
            shapes_out.append({
                "task_id": tid,
                "job_id": jid,
                "source": src,
                "shape_id": int(sh["id"]),
                "frame": fidx,
                "image_path": rel_img,
                "width": int(finfo["width"]),
                "height": int(finfo["height"]),
                "points": sh["points"],
                "old_attrs": old_attrs,
            })

    # Safety assertions
    assert not any(s["job_id"] in skip_jobs for s in shapes_out), "Protected job leaked into target shapes!"
    snap = {
        "labels": pkg_label,
        "spec_names": spec_names,
        "name_to_spec": name_to_spec,
        "skip_jobs": sorted(skip_jobs),
        "protected_jobs": protected_jobs,
        "protected_hashes": protected_hashes,
        "target_jobs": target_jobs,
        "shapes": shapes_out,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(snap, ensure_ascii=False), encoding="utf-8")

    print(f"Snapshot saved -> {out_p} ({out_p.stat().st_size / 1e6:.2f} MB)")
    print(f"Protected jobs ({len(protected_jobs)}): " + ", ".join(f"#{p['job_id']}({p['source']},{p['n_shapes']})" for p in protected_jobs))
    print(f"Target jobs ({len(target_jobs)}), total shapes={len(shapes_out)}")
    for tj in target_jobs:
        print(f"  Job #{tj['job_id']:2d} | {tj['source']} frames [{tj['start_frame']:3d}..{tj['stop_frame']:3d}] | {tj['n_shapes']:4d} shapes")


# ---------------------------------------------------------------------------
# Subcommand: infer
# ---------------------------------------------------------------------------
def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def write_prefill_report(
    report_path: Path,
    ckpt_path: str,
    opt_thresholds: dict[str, float],
    args: argparse.Namespace,
    preds: list[dict[str, Any]],
    elapsed: float,
) -> None:
    n_tot = len(preds)
    n_rev = sum(1 for p in preds if p["new_attrs"]["needs_review"])
    n_old_rev = sum(1 for p in preds if p["old_attrs"]["needs_review"])

    lines = [
        "# Stage 2 v1 Active-Learning Prefill Report",
        "",
        f"- Checkpoint: `{ckpt_path}`",
        f"- Inference time: **{elapsed:.1f}s** ({n_tot} instances)",
        f"- Optimal thresholds: `occluded={opt_thresholds['occluded']:.2f}`, `damage={opt_thresholds['damage']:.2f}`, `deformed={opt_thresholds['deformed']:.2f}`",
        f"- Triage thresholds: `pkg_conf<{args.pkg_conf_thr}`, `mat_conf<{args.mat_conf_thr}`, `margin<{args.margin_thr}`, "
        f"`occ in [{args.occ_lo},{args.occ_hi}]`, `dmg>={args.dmg_rev_thr}`, `def>={args.def_rev_thr}`",
        f"- **Overall `needs_review=true`**: **{n_old_rev} ({100*n_old_rev/max(1,n_tot):.1f}%) → {n_rev} ({100*n_rev/max(1,n_tot):.1f}%)** "
        f"(auto-accepted **{n_tot - n_rev}** / **{100*(n_tot-n_rev)/max(1,n_tot):.1f}%**)",
        "",
        "## Summary by Source",
        "| source | shapes | old review | new review | auto-accept % | frames w/ review | occ=1 | dmg=1 | def=1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for src in sorted({p["source"] for p in preds}):
        sub = [p for p in preds if p["source"] == src]
        nr = sum(1 for p in sub if p["new_attrs"]["needs_review"])
        nor = sum(1 for p in sub if p["old_attrs"]["needs_review"])
        n_fr = len({p["frame"] for p in sub if p["new_attrs"]["needs_review"]})
        tot_fr = len({p["frame"] for p in sub})
        n_occ = sum(1 for p in sub if p["new_attrs"]["occluded"])
        n_dmg = sum(1 for p in sub if p["new_attrs"]["damage"])
        n_def = sum(1 for p in sub if p["new_attrs"]["deformed"])
        lines.append(
            f"| `{src}` | {len(sub)} | {nor} ({100*nor/len(sub):.1f}%) | **{nr} ({100*nr/len(sub):.1f}%)** | "
            f"{100*(len(sub)-nr)/len(sub):.1f}% | {n_fr}/{tot_fr} | {n_occ} | {n_dmg} | {n_def} |"
        )

    lines.extend([
        "",
        "## Predicted Distributions (Old → New)",
        "",
        "### `package_type`",
        "| class | old | new |",
        "|---|---:|---:|",
    ])
    for c in PACKAGE_TYPES:
        lines.append(
            f"| `{c}` | {sum(1 for p in preds if p['old_attrs']['package_type'] == c)} | "
            f"{sum(1 for p in preds if p['new_attrs']['package_type'] == c)} |"
        )

    lines.extend(["", "### `material_type`", "| class | old | new |", "|---|---:|---:|"])
    for c in MATERIAL_TYPES:
        lines.append(
            f"| `{c}` | {sum(1 for p in preds if p['old_attrs']['material_type'] == c)} | "
            f"{sum(1 for p in preds if p['new_attrs']['material_type'] == c)} |"
        )

    lines.extend(["", "### Binary attributes (`true` count)", "| attr | old | new |", "|---|---:|---:|"])
    for bk in BINARY_ATTRS:
        lines.append(
            f"| `{bk}` | {sum(1 for p in preds if p['old_attrs'][bk])} | "
            f"{sum(1 for p in preds if p['new_attrs'][bk])} |"
        )

    # Trigger reason counts
    rcnt: Counter[str] = Counter()
    for p in preds:
        for r in p["review_reasons"]:
            rcnt[r] += 1
    lines.extend(["", "## Review Trigger Reasons", "| reason | count | % of total |", "|---|---:|---:|"])
    for r, cnt in rcnt.most_common():
        lines.append(f"| `{r}` | {cnt} | {100*cnt/max(1,n_tot):.1f}% |")

    # Per-job table (sorted by priority: defect/rare density + review count)
    lines.extend([
        "",
        "## Per-Job Review Breakdown (Sorted by Recommended Priority)",
        "| job | src | shapes | new review | auto-accept | occ=1 | dmg=1 | def=1 | rare pkg/mat |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    by_job: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for p in preds:
        by_job[p["job_id"]].append(p)
    job_rows = []
    for jid, sub in by_job.items():
        nr = sum(1 for p in sub if p["new_attrs"]["needs_review"])
        n_occ = sum(1 for p in sub if p["new_attrs"]["occluded"])
        n_dmg = sum(1 for p in sub if p["new_attrs"]["damage"])
        n_def = sum(1 for p in sub if p["new_attrs"]["deformed"])
        n_rare = sum(
            1 for p in sub
            if p["new_attrs"]["package_type"] in RARE_PKG or p["new_attrs"]["material_type"] in RARE_MAT
        )
        # Higher ROI score: 2D jobs (aq/cx) with rare/review items + d3 jobs rich in damage/deformed/rare
        roi = (n_dmg * 8 + n_def * 5 + n_rare * 2) / max(1, len(sub))
        job_rows.append((roi, jid, sub[0]["source"], len(sub), nr, n_occ, n_dmg, n_def, n_rare))
    job_rows.sort(key=lambda t: (-t[0], t[1]))
    for _, jid, src, ns, nr, n_occ, n_dmg, n_def, n_rare in job_rows:
        lines.append(
            f"| #{jid} | `{src}` | {ns} | {nr} ({100*nr/ns:.1f}%) | {100*(ns-nr)/ns:.1f}% | "
            f"{n_occ} | {n_dmg} | {n_def} | {n_rare} |"
        )

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def cmd_infer(args: argparse.Namespace) -> None:
    snap = json.loads(Path(args.snapshot).read_text(encoding="utf-8"))
    shapes = snap["shapes"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    schema = ckpt["schema"]
    opt_thr = ckpt["opt_thresholds"]
    imgsz = int(schema["imgsz"])
    context_scale = float(schema["context_scale"])
    backbone = str(schema["backbone"])

    model = Stage2AttrNet(backbone_name=backbone, pretrained=False, drop_rate=0.0)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.to(device).eval()

    # Group shapes by image path to decode each image once
    by_img: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sh in shapes:
        by_img[sh["image_path"]].append(sh)

    t0 = time.perf_counter()
    preds_out: list[dict[str, Any]] = []
    batch_crops: list[np.ndarray] = []
    batch_meta: list[dict[str, Any]] = []
    use_amp = device.type == "cuda"

    def flush_batch() -> None:
        if not batch_crops:
            return
        x = torch.from_numpy(np.stack(batch_crops, axis=0)).to(device, non_blocking=True)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            out = model(x)
        pkg_logits = out["package_type"].float().cpu().numpy()
        mat_logits = out["material_type"].float().cpu().numpy()
        occ_p = _sigmoid(out["occluded"].float().cpu().numpy())
        dmg_p = _sigmoid(out["damage"].float().cpu().numpy())
        def_p = _sigmoid(out["deformed"].float().cpu().numpy())
        pkg_probs = _softmax(pkg_logits)
        mat_probs = _softmax(mat_logits)

        for i, sh in enumerate(batch_meta):
            old = sh["old_attrs"]
            pp = pkg_probs[i]
            mp = mat_probs[i]
            p_order = np.argsort(-pp)
            m_order = np.argsort(-mp)
            pred_pkg = PACKAGE_TYPES[int(p_order[0])]
            conf_pkg = float(pp[p_order[0]])
            margin_pkg = float(pp[p_order[0]] - pp[p_order[1]])

            pred_mat = MATERIAL_TYPES[int(m_order[0])]
            conf_mat = float(mp[m_order[0]])
            margin_mat = float(mp[m_order[0]] - mp[m_order[1]])

            po = float(occ_p[i])
            pd = float(dmg_p[i])
            pf = float(def_p[i])

            final_pkg = pred_pkg
            final_mat = pred_mat
            final_occ = po >= float(opt_thr["occluded"])
            final_dmg = pd >= float(opt_thr["damage"])
            final_def = pf >= float(opt_thr["deformed"])

            reasons: list[str] = []

            # Prior-aware fusion
            if old["material_type"] == "vacuum":
                final_mat = "vacuum"
                if pred_mat != "vacuum":
                    reasons.append("prior_vacuum_conflict")
            if old["damage"]:
                reasons.append("legacy_broken")
                if not final_dmg and not final_def:
                    final_dmg = True

            # Active-learning uncertainty & high-value triggers
            if conf_pkg < args.pkg_conf_thr or margin_pkg < args.margin_thr:
                reasons.append("low_pkg_conf")
            if conf_mat < args.mat_conf_thr or margin_mat < args.margin_thr:
                reasons.append("low_mat_conf")
            if args.occ_lo <= po <= args.occ_hi:
                reasons.append("uncertain_occ")
            if pd >= args.dmg_rev_thr or old["damage"]:
                reasons.append("suspect_damage")
            if pf >= args.def_rev_thr:
                reasons.append("suspect_deformed")
            if final_pkg in RARE_PKG or old["package_type"] in RARE_PKG:
                reasons.append("rare_pkg")
            if final_mat in RARE_MAT or old["material_type"] in RARE_MAT:
                reasons.append("rare_mat")
            if {old["package_type"], final_pkg} == {"box", "bag"}:
                reasons.append("box_bag_conflict")

            # Deduplicate preserving order
            reasons = list(dict.fromkeys(reasons))
            needs_review = len(reasons) > 0

            preds_out.append({
                "task_id": sh["task_id"],
                "job_id": sh["job_id"],
                "source": sh["source"],
                "shape_id": sh["shape_id"],
                "frame": sh["frame"],
                "image_path": sh["image_path"],
                "old_attrs": old,
                "new_attrs": {
                    "package_type": final_pkg,
                    "material_type": final_mat,
                    "occluded": bool(final_occ),
                    "damage": bool(final_dmg),
                    "deformed": bool(final_def),
                    "needs_review": bool(needs_review),
                },
                "probs": {
                    "pkg_pred": pred_pkg,
                    "pkg_conf": round(conf_pkg, 4),
                    "pkg_margin": round(margin_pkg, 4),
                    "mat_pred": pred_mat,
                    "mat_conf": round(conf_mat, 4),
                    "mat_margin": round(margin_mat, 4),
                    "occluded": round(po, 4),
                    "damage": round(pd, 4),
                    "deformed": round(pf, 4),
                },
                "review_reasons": reasons,
            })

        batch_crops.clear()
        batch_meta.clear()

    total_imgs = len(by_img)
    for idx_img, (rel_img, shs) in enumerate(sorted(by_img.items()), start=1):
        img_rgb = imread_rgb_unicode(ROOT / rel_img)
        for sh in shs:
            pts = np.asarray(sh["points"], dtype=np.float32).reshape(-1, 2)
            crop = extract_rgbm_crop(
                img_rgb=img_rgb,
                poly_xy=pts,
                out_size=imgsz,
                context_scale=context_scale,
                augment=False,
            )
            batch_crops.append(crop)
            batch_meta.append(sh)
            if len(batch_crops) >= args.batch:
                flush_batch()
        if idx_img % 250 == 0 or idx_img == total_imgs:
            print(f"Processed {idx_img}/{total_imgs} images ({len(preds_out)}/{len(shapes)} shapes)", flush=True)
    flush_batch()
    elapsed = time.perf_counter() - t0

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    preds_path = out_dir / "prefill_preds.jsonl"
    with preds_path.open("w", encoding="utf-8") as fout:
        for p in preds_out:
            fout.write(json.dumps(p, ensure_ascii=False) + "\n")

    report_path = out_dir / "prefill_report.md"
    write_prefill_report(report_path, str(args.ckpt), opt_thr, args, preds_out, elapsed)
    print(f"Done in {elapsed:.1f}s -> {preds_path}")
    print(f"Report -> {report_path}")


# ---------------------------------------------------------------------------
# Subcommand: push
# ---------------------------------------------------------------------------
def cmd_push(args: argparse.Namespace) -> None:
    snap = json.loads(Path(args.snapshot).read_text(encoding="utf-8"))
    skip_jobs = set(int(j) for j in args.skip_jobs)
    name_to_spec = {k: int(v) for k, v in snap["name_to_spec"].items()}
    spec_to_name = {int(v): k for k, v in name_to_spec.items()}

    preds_by_task: dict[int, dict[int, dict[str, Any]]] = defaultdict(dict)
    total_preds = 0
    with Path(args.preds).open("r", encoding="utf-8") as fin:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if int(rec["job_id"]) in skip_jobs:
                raise RuntimeError(f"Refusing to push protected job #{rec['job_id']}!")
            preds_by_task[int(rec["task_id"])][int(rec["shape_id"])] = rec
            total_preds += 1
    print(f"Loaded {total_preds} predictions across tasks {sorted(preds_by_task.keys())}")

    headers = cvat_login(args.cvat_url, args.user, args.password)

    # Patch each target task in chunks
    for tid in sorted(preds_by_task.keys()):
        pmap = preds_by_task[tid]
        ann = cvat_get(args.cvat_url, f"/api/tasks/{tid}/annotations", headers)
        modified: list[dict[str, Any]] = []
        for sh in ann["shapes"]:
            sid = int(sh["id"])
            if sid not in pmap:
                continue
            rec = pmap[sid]
            new_a = rec["new_attrs"]
            # Rebuild attributes strictly keeping all 6 specs
            existing = {int(a["spec_id"]): a for a in sh.get("attributes", [])}
            updated_attrs = []
            for aname in ATTR_ORDER:
                spid = name_to_spec[aname]
                val = new_a[aname]
                val_str = format_bool(val) if isinstance(val, bool) else str(val)
                updated_attrs.append({"spec_id": spid, "value": val_str})
            # Preserve any unknown future spec if ever present
            for spid, obj in existing.items():
                if spid not in spec_to_name:
                    updated_attrs.append(obj)
            sh_copy = dict(sh)
            sh_copy["attributes"] = updated_attrs
            sh_copy["occluded"] = bool(new_a["occluded"])
            modified.append(sh_copy)

        assert len(modified) == len(pmap), f"Task {tid}: matched {len(modified)} vs expected {len(pmap)}"
        for i in range(0, len(modified), args.chunk_size):
            chunk = modified[i : i + args.chunk_size]
            status, body = cvat_patch(
                args.cvat_url,
                f"/api/tasks/{tid}/annotations?action=update",
                headers,
                {"shapes": chunk, "tracks": [], "tags": []},
            )
            if status != 200:
                raise RuntimeError(f"Task {tid} chunk {i} failed: HTTP {status} -> {body[:500]}")
        print(f"Task {tid}: pushed {len(modified)} shapes (chunks of {args.chunk_size}, all HTTP 200)")

    # Post-push verification: protected job hashes + enum integrity + total count
    print("\n=== Post-push Verification ===")
    all_jobs = cvat_get(args.cvat_url, "/api/jobs?page_size=200", headers)["results"]
    job_ranges = {int(j["id"]): (int(j["task_id"]), int(j["start_frame"]), int(j["stop_frame"])) for j in all_jobs}

    task_anns: dict[int, list[dict[str, Any]]] = {}
    grand_total = 0
    for tid in (1, 2, 3, 4):
        shs = cvat_get(args.cvat_url, f"/api/tasks/{tid}/annotations", headers)["shapes"]
        task_anns[tid] = shs
        grand_total += len(shs)
        c_pkg, c_mat, c_bin = Counter(), Counter(), Counter()
        for sh in shs:
            amap = {spec_to_name[int(a["spec_id"])]: str(a["value"]) for a in sh["attributes"]}
            assert amap["package_type"] in PACKAGE_TYPES, f"Bad pkg in task {tid} shape {sh['id']}"
            assert amap["material_type"] in MATERIAL_TYPES, f"Bad mat in task {tid} shape {sh['id']}"
            c_pkg[amap["package_type"]] += 1
            c_mat[amap["material_type"]] += 1
            if bool(sh.get("occluded", False)):
                c_bin["occluded"] += 1
            for bk in ("damage", "deformed", "needs_review"):
                if parse_bool(amap.get(bk, "false")):
                    c_bin[bk] += 1
        print(f"Task {tid}: {len(shs)} shapes | pkg={dict(c_pkg)} | mat={dict(c_mat)} | true={dict(c_bin)}")

    for jid_str, expected_hash in snap["protected_hashes"].items():
        jid = int(jid_str)
        tid, f0, f1 = job_ranges[jid]
        cur_shs = [s for s in task_anns[tid] if f0 <= int(s["frame"]) <= f1]
        cur_hash = hash_job_shapes(cur_shs)
        assert cur_hash == expected_hash, f"PROTECTED JOB #{jid} HASH MISMATCH! before={expected_hash} after={cur_hash}"
        print(f"Protected Job #{jid} (task {tid}, frames {f0}..{f1}, {len(cur_shs)} shapes): SHA-256 UNCHANGED ✓")

    print(f"GRAND TOTAL shapes = {grand_total}")
    assert grand_total == 7153, f"Unexpected grand total: {grand_total}"


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 2 active-learning prefill for CVAT")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_pull = sub.add_parser("pull")
    p_pull.add_argument("--cvat-url", default="http://localhost:8080")
    p_pull.add_argument("--user", default="admin")
    p_pull.add_argument("--password", default="admin")
    p_pull.add_argument("--skip-jobs", nargs="+", type=int, default=[1, 2, 7])
    p_pull.add_argument("--out", default=str(ROOT / "data" / "cvat_snapshots" / "unreviewed_before_v1.json"))
    p_pull.set_defaults(func=cmd_pull)

    p_inf = sub.add_parser("infer")
    p_inf.add_argument("--snapshot", default=str(ROOT / "data" / "cvat_snapshots" / "unreviewed_before_v1.json"))
    p_inf.add_argument("--ckpt", default=str(ROOT / "runs" / "stage2" / "convnext_tiny_v1" / "best.pt"))
    p_inf.add_argument("--batch", type=int, default=64)
    p_inf.add_argument("--out-dir", default=str(ROOT / "runs" / "stage2" / "convnext_tiny_v1" / "active_learning"))
    p_inf.add_argument("--pkg-conf-thr", type=float, default=0.85)
    p_inf.add_argument("--mat-conf-thr", type=float, default=0.85)
    p_inf.add_argument("--margin-thr", type=float, default=0.50)
    p_inf.add_argument("--occ-lo", type=float, default=0.25)
    p_inf.add_argument("--occ-hi", type=float, default=0.70)
    p_inf.add_argument("--dmg-rev-thr", type=float, default=0.25)
    p_inf.add_argument("--def-rev-thr", type=float, default=0.30)
    p_inf.set_defaults(func=cmd_infer)

    p_push = sub.add_parser("push")
    p_push.add_argument("--snapshot", default=str(ROOT / "data" / "cvat_snapshots" / "unreviewed_before_v1.json"))
    p_push.add_argument("--preds", default=str(ROOT / "runs" / "stage2" / "convnext_tiny_v1" / "active_learning" / "prefill_preds.jsonl"))
    p_push.add_argument("--cvat-url", default="http://localhost:8080")
    p_push.add_argument("--user", default="admin")
    p_push.add_argument("--password", default="admin")
    p_push.add_argument("--chunk-size", type=int, default=500)
    p_push.add_argument("--skip-jobs", nargs="+", type=int, default=[1, 2, 7])
    p_push.set_defaults(func=cmd_push)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
