"""Create a CVAT Project (`stage1-25x100`) and import all 25 datasets (25 x 100 = 2,500 imgs)
from `data/stage1_25x100_roi` via Connected File Share (`yolo-seg-attr-data/stage1_25x100_roi/...`).

Each of the 25 datasets becomes 1 CVAT Task (100 frames, 1 Job) with single-class
`package` polygon annotations loaded directly from `data/stage1_25x100_roi/labels/`.

Usage:
  python3 tools/import_25x100_to_cvat.py
"""
from __future__ import annotations

import argparse
import csv
import json
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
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
        time.sleep(1.0)
    raise TimeoutError(f"Timed out waiting for CVAT request {rq_id}")


def parse_yolo_seg_label(lbl_path: Path, w: float, h: float) -> list[list[float]]:
    if not lbl_path.is_file():
        return []
    polys: list[list[float]] = []
    for line in lbl_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 7:
            continue
        coords = [float(v) for v in parts[1:]]
        if len(coords) % 2 != 0:
            coords = coords[:-1]
        if len(coords) < 6:
            continue
        pts: list[float] = []
        for i in range(0, len(coords), 2):
            pts.append(round(min(w, max(0.0, coords[i] * w)), 2))
            pts.append(round(min(h, max(0.0, coords[i + 1] * h)), 2))
        polys.append(pts)
    return polys


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cvat-url", default="http://127.0.0.1:8080")
    ap.add_argument("--user", default="admin")
    ap.add_argument("--password", default="admin1234")
    ap.add_argument("--project-name", default="stage1-25x100")
    ap.add_argument("--data-dir", default=str(ROOT / "data" / "stage1_25x100_roi"))
    ap.add_argument("--share-prefix", default="yolo-seg-attr-data/stage1_25x100_roi")
    ap.add_argument("--chunk-size", type=int, default=500)
    ap.add_argument("--image-quality", type=int, default=85)
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    manifest_csv = data_dir / "manifest.csv"
    assert manifest_csv.is_file(), f"Missing {manifest_csv}"

    # Group rows by (modality, dataset) preserving deterministic order
    by_ds: dict[str, list[dict[str, str]]] = defaultdict(list)
    with manifest_csv.open("r", encoding="utf-8") as fin:
        for row in csv.DictReader(fin):
            task_key = f"{row['modality'].lower()}_{row['dataset']}"
            by_ds[task_key].append(row)

    headers = cvat_login(args.cvat_url, args.user, args.password)

    # Find or create project
    _, projs = api_req(args.cvat_url, "GET", "/api/projects?page_size=100", headers)
    proj = next((p for p in projs["results"] if p["name"] == args.project_name), None)
    if proj is None:
        _, proj = api_req(
            args.cvat_url,
            "POST",
            "/api/projects",
            headers,
            {
                "name": args.project_name,
                "labels": [
                    {
                        "name": "package",
                        "color": "#00c853",
                        "type": "polygon",
                        "attributes": [],
                    }
                ],
            },
        )
        print(f"Created Project #{proj['id']} '{args.project_name}'", flush=True)
    else:
        print(f"Using existing Project #{proj['id']} '{args.project_name}'", flush=True)

    pid = int(proj["id"])
    _, lbls = api_req(args.cvat_url, "GET", f"/api/labels?project_id={pid}", headers)
    pkg_lbl = [l for l in lbls["results"] if l["name"] == "package"][0]
    label_id = int(pkg_lbl["id"])

    _, existing_resp = api_req(args.cvat_url, "GET", f"/api/tasks?project_id={pid}&page_size=200", headers)
    existing_by_name = {t["name"]: int(t["id"]) for t in existing_resp["results"]}

    tot_tasks = 0
    tot_frames = 0
    tot_shapes = 0

    for task_name in sorted(by_ds.keys()):
        if task_name in existing_by_name:
            print(f"[SKIP] Task '{task_name}' already exists (id={existing_by_name[task_name]})", flush=True)
            continue

        rows = sorted(by_ds[task_name], key=lambda r: r["out_image"])
        server_files = [f"{args.share_prefix}/{r['out_image']}" for r in rows]
        by_fname = {Path(r["out_image"]).name: r for r in rows}

        _, task_obj = api_req(
            args.cvat_url,
            "POST",
            "/api/tasks",
            headers,
            {
                "name": task_name,
                "project_id": pid,
                "segment_size": len(rows),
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
        assert len(frames) == len(rows), f"{task_name}: frame mismatch {len(frames)} vs {len(rows)}"

        shapes_payload: list[dict[str, Any]] = []
        for fidx, finfo in enumerate(frames):
            fn = Path(finfo["name"]).name
            row = by_fname[fn]
            w, h = float(finfo["width"]), float(finfo["height"])
            polys = parse_yolo_seg_label(data_dir / row["out_label"], w, h)
            for pts in polys:
                shapes_payload.append({
                    "type": "polygon",
                    "occluded": False,
                    "outside": False,
                    "z_order": 0,
                    "rotation": 0.0,
                    "points": pts,
                    "frame": fidx,
                    "label_id": label_id,
                    "group": 0,
                    "source": "manual",
                    "attributes": [],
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
        n_saved = len(ann_check["shapes"])
        assert n_saved == len(shapes_payload), f"{task_name}: saved {n_saved} != sent {len(shapes_payload)}"

        tot_tasks += 1
        tot_frames += len(frames)
        tot_shapes += n_saved
        print(f"  Task #{tid:2d} | {task_name:<36} | {len(frames):3d} frames | {n_saved:4d} polygons", flush=True)

    print(f"\n=== DONE: Project #{pid} '{args.project_name}' | {tot_tasks} new tasks | {tot_frames} frames | {tot_shapes} polygons ===")


if __name__ == "__main__":
    main()
