"""Import the 5 curated COCO datasets under ~/data/AI-Dataset/train into CVAT Project #1 (`seg-attr`).

Uses CVAT's mounted Connected File Share (`AI-Dataset/train/...`) so images are
imported directly from local disk without HTTP upload duplication, then uploads
mapped V2.1 polygon annotations (`package_type`, `material_type`, `damage`,
`needs_review`), applying any reviewed `vacuum_ids.json` overrides.

Usage:
  python3 tools/import_5src_to_cvat.py \
    --cvat-url http://127.0.0.1:8080 \
    --user admin --password admin1234 \
    --project-id 1
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

SOURCES = [
    ("2d-1105-1107-1108-601", "bs", "instances_Train.json", 100),
    ("2d-anqing-402", "aq", "instances_Train.json", 100),
    ("2d-changxing-785", "cx", "instances_Train.json", 100),
    ("3d-to-2d-545", "d3", "2d_nc.json", 100),
    ("nc-91", "nc", "instances_Train.json", 100),
]

VALID_CATS = {"bag", "box", "mail", "bubble_bag", "box_in_bag", "bubble_box"}


def _opener() -> urllib.request.OpenerDirector:
    # Bypass HTTP_PROXY for localhost CVAT API calls
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


OPENER = _opener()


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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cvat-url", default="http://127.0.0.1:8080")
    ap.add_argument("--user", default="admin")
    ap.add_argument("--password", default="admin1234")
    ap.add_argument("--project-id", type=int, default=1)
    ap.add_argument("--src-root", default="/home/oddeye/data/AI-Dataset/train")
    ap.add_argument("--share-prefix", default="AI-Dataset/train")
    ap.add_argument("--vacuum-json", default=str(ROOT / "data" / "stage2_5src" / "vacuum_ids.json"))
    ap.add_argument("--manifest", default=str(ROOT / "data" / "stage2_5src" / "manifest.jsonl"))
    ap.add_argument("--chunk-size", type=int, default=500)
    ap.add_argument("--image-quality", type=int, default=85)
    args = ap.parse_args()

    headers = cvat_login(args.cvat_url, args.user, args.password)
    vac_keys = load_vacuum_keys(Path(args.vacuum_json), Path(args.manifest))
    print(f"Logged in to {args.cvat_url} | vacuum overrides={len(vac_keys)}", flush=True)

    # Fetch Project label + attribute spec IDs
    _, lbl_resp = api_req(args.cvat_url, "GET", f"/api/labels?project_id={args.project_id}", headers)
    pkg_labels = [l for l in lbl_resp["results"] if l["name"] == "package"]
    assert pkg_labels, f"Label 'package' not found in project {args.project_id}"
    pkg_lbl = pkg_labels[0]
    label_id = int(pkg_lbl["id"])
    spec_id = {a["name"]: int(a["id"]) for a in pkg_lbl["attributes"]}
    for req_attr in ("package_type", "material_type", "damage", "needs_review"):
        assert req_attr in spec_id, f"Missing attribute {req_attr!r} in project {args.project_id}"
    print(f"Project #{args.project_id} label 'package' id={label_id} | specs={spec_id}", flush=True)

    # Check existing tasks in project to avoid duplicating
    _, existing_resp = api_req(args.cvat_url, "GET", f"/api/tasks?project_id={args.project_id}&page_size=200", headers)
    existing_by_name = {t["name"]: int(t["id"]) for t in existing_resp["results"]}

    src_root = Path(args.src_root)
    summary_rows: list[dict[str, Any]] = []

    for ds_name, tag, json_name, seg_size in SOURCES:
        if ds_name in existing_by_name:
            print(f"\n[SKIP] Task '{ds_name}' already exists (id={existing_by_name[ds_name]})", flush=True)
            continue

        ds_dir = src_root / ds_name
        jf = ds_dir / "annotations" / json_name
        coco = json.loads(jf.read_text(encoding="utf-8"))
        cat_name = {int(c["id"]): c["name"] for c in coco["categories"]}
        anns_by_img: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for a in coco["annotations"]:
            anns_by_img[int(a["image_id"])].append(a)

        # Pick image subfolder matching COCO file_name (prefer Train if present)
        sub_name = "Train"
        img_dir = ds_dir / "images" / sub_name
        if not img_dir.is_dir():
            sub_name = "train"
            img_dir = ds_dir / "images" / sub_name

        # Build sorted list of images present on disk
        images_sorted = sorted(coco["images"], key=lambda im: im["file_name"])
        server_files: list[str] = []
        img_by_fname: dict[str, dict[str, Any]] = {}
        missing_imgs = 0
        for im in images_sorted:
            fn = im["file_name"]
            if (img_dir / fn).is_file():
                server_files.append(f"{args.share_prefix}/{ds_name}/images/{sub_name}/{fn}")
                img_by_fname[fn] = im
            else:
                missing_imgs += 1

        assert server_files, f"No images found for {ds_name} under {img_dir}"
        print(f"\n=== [{ds_name}] ({tag}) | imgs={len(server_files)} (missing={missing_imgs}) ===", flush=True)

        # 1. Create task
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
        print(f"  Created Task #{tid} (segment_size={seg_size})", flush=True)

        # 2. Attach server_files from Connected file share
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
        rq_id = data_resp.get("rq_id")
        if rq_id:
            wait_request(args.cvat_url, headers, rq_id)
        print(f"  Data attached & chunks built for Task #{tid}", flush=True)

        # 3. Read back frame index -> filename mapping from CVAT
        _, meta = api_req(args.cvat_url, "GET", f"/api/tasks/{tid}/data/meta", headers)
        frames = meta["frames"]
        assert len(frames) == len(server_files), f"Frame count mismatch: {len(frames)} vs {len(server_files)}"

        shapes_payload: list[dict[str, Any]] = []
        c_pkg, c_mat, c_bin = Counter(), Counter(), Counter()
        skipped_anns = 0

        for fidx, finfo in enumerate(frames):
            fname = Path(finfo["name"]).name
            w = float(finfo["width"])
            h = float(finfo["height"])
            im = img_by_fname[fname]

            for a in anns_by_img.get(int(im["id"]), []):
                cname = cat_name.get(int(a["category_id"]), "")
                if cname not in VALID_CATS:
                    skipped_anns += 1
                    continue
                polys: list[list[tuple[float, float]]] = []
                for seg in a.get("segmentation", []):
                    if isinstance(seg, list) and len(seg) >= 6:
                        pts = [(float(seg[i]), float(seg[i + 1])) for i in range(0, len(seg) - 1, 2)]
                        polys.append(pts)
                if not polys:
                    skipped_anns += 1
                    continue
                pts = max(polys, key=poly_area)
                pts = [(min(w, max(0.0, x)), min(h, max(0.0, y))) for x, y in pts]
                if poly_area(pts) < 16.0:
                    skipped_anns += 1
                    continue

                vac_key = f"{tag}|{fname}|{int(a['id'])}"
                v2 = map_legacy_to_v21(cname, a.get("attributes"), is_vacuum=(vac_key in vac_keys))
                c_pkg[v2["package_type"]] += 1
                c_mat[v2["material_type"]] += 1
                if v2["damage"]:
                    c_bin["damage"] += 1
                if v2["needs_review"]:
                    c_bin["needs_review"] += 1

                flat_pts: list[float] = []
                for x, y in pts:
                    flat_pts.append(round(x, 2))
                    flat_pts.append(round(y, 2))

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

        # 4. Upload shapes in chunks
        for i in range(0, len(shapes_payload), args.chunk_size):
            chunk = shapes_payload[i : i + args.chunk_size]
            api_req(
                args.cvat_url,
                "PATCH",
                f"/api/tasks/{tid}/annotations?action=create",
                headers,
                {"shapes": chunk, "tracks": [], "tags": []},
            )

        # 5. Verify uploaded shape count & jobs
        _, ann_check = api_req(args.cvat_url, "GET", f"/api/tasks/{tid}/annotations", headers)
        _, jobs_check = api_req(args.cvat_url, "GET", f"/api/jobs?task_id={tid}&page_size=200", headers)
        n_saved = len(ann_check["shapes"])
        n_jobs = int(jobs_check["count"])
        assert n_saved == len(shapes_payload), f"Shape count mismatch: saved={n_saved} vs sent={len(shapes_payload)}"

        print(
            f"  Uploaded {n_saved} polygons across {n_jobs} jobs (skipped={skipped_anns})\n"
            f"    pkg={dict(c_pkg)}\n"
            f"    mat={dict(c_mat)}\n"
            f"    bin={dict(c_bin)}",
            flush=True,
        )
        summary_rows.append({
            "task_id": tid,
            "name": ds_name,
            "frames": len(frames),
            "jobs": n_jobs,
            "shapes": n_saved,
            "pkg": dict(c_pkg),
            "mat": dict(c_mat),
            "bin": dict(c_bin),
        })

    print("\n=== IMPORT COMPLETE ===")
    tot_f = sum(r["frames"] for r in summary_rows)
    tot_j = sum(r["jobs"] for r in summary_rows)
    tot_s = sum(r["shapes"] for r in summary_rows)
    print(f"Imported {len(summary_rows)} tasks | {tot_f} frames | {tot_j} jobs | {tot_s} polygons")


if __name__ == "__main__":
    main()
