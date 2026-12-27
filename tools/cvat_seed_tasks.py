"""Create the 4 package_v2 tasks (nc, aq, cx, d3) in local CVAT via REST API using Connected File Share
and upload their rule-prefilled CVAT 1.1 XML annotations.

Usage:
  .\\.env\\python.exe tools\\cvat_seed_tasks.py
  .\\.env\\python.exe tools\\cvat_seed_tasks.py --url http://localhost:8080 --project package_v2 --tasks nc
"""
from __future__ import annotations

import argparse
import base64
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import requests

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_TASKS: list[dict[str, Any]] = [
    {
        "name": "nc",
        "share_dir": "raw/nc-91张/images/Train/",
        "xml": ROOT / "data" / "cvat_prefill" / "nc" / "annotations.xml",
        "expected_images": 91,
        "expected_shapes": 1020,
    },
    {
        "name": "aq",
        "share_dir": "raw/2d-安庆-402张/2d-安庆-402张/images/Train/",
        "xml": ROOT / "data" / "cvat_prefill" / "aq" / "annotations.xml",
        "expected_images": 402,
        "expected_shapes": 431,
    },
    {
        "name": "cx",
        "share_dir": "raw/2d新规则-长兴-785张/2d新规则-长兴-785张/images/Train/",
        "xml": ROOT / "data" / "cvat_prefill" / "cx" / "annotations.xml",
        "expected_images": 785,
        "expected_shapes": 833,
    },
    {
        "name": "d3",
        "share_dir": "raw/3d转2d-545/3d转2d-545/images/Train/",
        "xml": ROOT / "data" / "cvat_prefill" / "d3" / "annotations.xml",
        "expected_images": 542,
        "expected_shapes": 4869,
    },
]


def wait_request(sess: requests.Session, base: str, rq_id: str, label: str, timeout: int = 300) -> dict[str, Any]:
    deadline = time.time() + timeout
    while time.time() < deadline:
        r = sess.get(f"{base}/api/requests/{rq_id}", timeout=30)
        r.raise_for_status()
        data = r.json()
        status = data.get("status")
        if status == "finished":
            return data
        if status == "failed":
            raise RuntimeError(f"[{label}] request {rq_id} failed: {data.get('message')}")
        time.sleep(1.5)
    raise TimeoutError(f"[{label}] request {rq_id} did not finish within {timeout}s")


def wait_task_status(sess: requests.Session, base: str, tid: int, label: str, timeout: int = 300) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        r = sess.get(f"{base}/api/tasks/{tid}/status", timeout=30)
        r.raise_for_status()
        data = r.json()
        state = data.get("state")
        if state == "Finished":
            return
        if state == "Failed":
            raise RuntimeError(f"[{label}] task {tid} data failed: {data.get('message')}")
        time.sleep(1.5)
    raise TimeoutError(f"[{label}] task {tid} data did not finish within {timeout}s")


def align_xml_frame_names(xml_path: Path, cvat_frames: list[dict[str, Any]]) -> bytes:
    """Rewrite <image name=...> in-memory to match CVAT's stored frame names exactly."""
    by_base = {Path(f["name"]).name: f["name"] for f in cvat_frames}
    tree = ET.parse(str(xml_path))
    root = tree.getroot()
    rewritten = 0
    for img_el in root.findall("image"):
        old_name = img_el.attrib["name"]
        base = Path(old_name).name
        target = by_base.get(base)
        if target and target != old_name:
            img_el.attrib["name"] = target
            rewritten += 1
    if rewritten:
        print(f"    aligned {rewritten} XML image name(s) to match CVAT frame prefix (sample: {cvat_frames[0]['name']})")
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def upload_annotations_tus(sess: requests.Session, base: str, tid: int, xml_bytes: bytes, label: str) -> str | None:
    url = f"{base}/api/tasks/{tid}/annotations"
    params = {"format": "CVAT 1.1", "location": "local", "filename": "annotations.xml"}
    # 1. Upload-Start
    r = sess.post(url, params=params, headers={"Upload-Start": ""}, timeout=30)
    r.raise_for_status()
    # 2. Create TUS resource
    meta = "filename " + base64.b64encode(b"annotations.xml").decode("ascii")
    r_create = sess.post(
        url,
        params=params,
        headers={
            "Tus-Resumable": "1.0.0",
            "Upload-Length": str(len(xml_bytes)),
            "Upload-Metadata": meta,
        },
        timeout=30,
    )
    r_create.raise_for_status()
    loc = r_create.headers.get("Location")
    if not loc:
        raise RuntimeError(f"[{label}] TUS POST returned no Location header: {r_create.headers}")
    if loc.startswith("/"):
        loc = base + loc
    # 3. PATCH file bytes
    r_patch = sess.patch(
        loc,
        data=xml_bytes,
        headers={
            "Tus-Resumable": "1.0.0",
            "Upload-Offset": "0",
            "Content-Type": "application/offset+octet-stream",
        },
        timeout=120,
    )
    r_patch.raise_for_status()
    # 4. Upload-Finish
    r_fin = sess.post(
        url,
        params=params,
        headers={"Upload-Finish": "", "Content-Type": "application/json"},
        json={"filename": "annotations.xml"},
        timeout=30,
    )
    r_fin.raise_for_status()
    if r_fin.headers.get("Content-Type", "").startswith("application/json") and r_fin.text.strip():
        return r_fin.json().get("rq_id")
    return None


def upload_annotations(sess: requests.Session, base: str, tid: int, xml_bytes: bytes, label: str) -> None:
    url = f"{base}/api/tasks/{tid}/annotations"
    params = {"format": "CVAT 1.1", "location": "local"}
    r = sess.post(
        url,
        params=params,
        files={"annotation_file": ("annotations.xml", xml_bytes, "application/xml")},
        timeout=120,
    )
    if r.status_code in (400, 415):
        print(f"    multipart returned HTTP {r.status_code}, switching to TUS upload...")
        rq_id = upload_annotations_tus(sess, base, tid, xml_bytes, label)
        if rq_id:
            wait_request(sess, base, rq_id, f"{label}:import_annotations")
        return
    r.raise_for_status()
    if r.status_code == 202 and r.text.strip():
        rq_id = r.json().get("rq_id")
        if rq_id:
            wait_request(sess, base, rq_id, f"{label}:import_annotations")


def main() -> None:
    ap = argparse.ArgumentParser(description="Seed package_v2 tasks into local CVAT")
    ap.add_argument("--url", default="http://localhost:8080")
    ap.add_argument("--username", default="admin")
    ap.add_argument("--password", default="admin")
    ap.add_argument("--project", default="package_v2")
    ap.add_argument("--segment-size", type=int, default=100)
    ap.add_argument("--tasks", nargs="+", default=["nc", "aq", "cx", "d3"])
    ap.add_argument("--force", action="store_true", help="Recreate matching tasks if they already exist")
    args = ap.parse_args()

    base = args.url.rstrip("/")
    sess = requests.Session()
    r = sess.post(f"{base}/api/auth/login", json={"username": args.username, "password": args.password}, timeout=20)
    r.raise_for_status()
    tok = r.json()["key"]
    sess.headers["Authorization"] = f"Token {tok}"

    # Look up project id
    r = sess.get(f"{base}/api/projects", params={"name": args.project}, timeout=20)
    r.raise_for_status()
    matches = [p for p in r.json()["results"] if p["name"] == args.project]
    if not matches:
        raise SystemExit(f"Project '{args.project}' not found in CVAT at {base}")
    pid = matches[0]["id"]
    print(f"Target project: {args.project} (id={pid})")

    # Build label id -> attribute metadata lookup for verification
    lbl_res = sess.get(f"{base}/api/labels", params={"project_id": pid}, timeout=20).json()["results"]
    attr_id_to_name = {a["id"]: a["name"] for l in lbl_res for a in l["attributes"]}

    # Existing tasks under project
    existing_list = sess.get(f"{base}/api/tasks", params={"project_id": pid, "page_size": 100}, timeout=20).json()["results"]
    existing_by_name = {t["name"]: t for t in existing_list}

    task_map = {t["name"]: t for t in DEFAULT_TASKS}
    summary = []

    for name in args.tasks:
        if name not in task_map:
            raise SystemExit(f"Unknown task '{name}'. Valid: {list(task_map)}")
        spec = task_map[name]
        print(f"\n=== Task: {name} ===")

        if name in existing_by_name:
            t_old = existing_by_name[name]
            if not args.force:
                anns_old = sess.get(f"{base}/api/tasks/{t_old['id']}/annotations", timeout=30).json()
                n_sh = len(anns_old.get("shapes", []))
                if t_old["size"] == spec["expected_images"] and n_sh == spec["expected_shapes"]:
                    print(f"  SKIP (already complete): id={t_old['id']}, images={t_old['size']}, shapes={n_sh}")
                    summary.append((name, t_old["id"], t_old["size"], n_sh, []))
                    continue
                print(f"  Existing task id={t_old['id']} incomplete (size={t_old['size']}, shapes={n_sh}); recreating...")
            sess.delete(f"{base}/api/tasks/{t_old['id']}", timeout=30).raise_for_status()

        # 1. Create task
        r_task = sess.post(
            f"{base}/api/tasks",
            json={"name": name, "project_id": pid, "segment_size": args.segment_size},
            timeout=30,
        )
        r_task.raise_for_status()
        tid = r_task.json()["id"]
        print(f"  created task id={tid} (segment_size={args.segment_size})")

        # 2. Attach Connected File Share images
        r_data = sess.post(
            f"{base}/api/tasks/{tid}/data",
            json={
                "image_quality": 90,
                "use_zip_chunks": True,
                "use_cache": True,
                "sorting_method": "lexicographical",
                "server_files": [spec["share_dir"]],
            },
            timeout=60,
        )
        r_data.raise_for_status()
        if r_data.status_code == 202 and r_data.text.strip() and r_data.json().get("rq_id"):
            wait_request(sess, base, r_data.json()["rq_id"], f"{name}:attach_data")
        else:
            wait_task_status(sess, base, tid, f"{name}:attach_data")

        # 3. Inspect frame naming and align XML
        meta = sess.get(f"{base}/api/tasks/{tid}/data/meta", timeout=30).json()
        frames = meta.get("frames", [])
        print(f"  attached {len(frames)} frames (first: {frames[0]['name'] if frames else 'NONE'})")

        xml_bytes = align_xml_frame_names(spec["xml"], frames)

        # 4. Upload prefilled CVAT 1.1 XML
        print(f"  uploading annotations from {spec['xml'].relative_to(ROOT)}...")
        upload_annotations(sess, base, tid, xml_bytes, name)

        # 5. Verify exact counts + attributes
        t_info = sess.get(f"{base}/api/tasks/{tid}", timeout=30).json()
        anns = sess.get(f"{base}/api/tasks/{tid}/annotations", timeout=60).json()
        shapes = anns.get("shapes", [])
        jobs = sess.get(f"{base}/api/jobs", params={"task_id": tid, "page_size": 100}, timeout=30).json()["results"]
        job_ids = [j["id"] for j in jobs]

        print(f"  VERIFIED task id={tid}: size={t_info['size']} (expected {spec['expected_images']}), "
              f"shapes={len(shapes)} (expected {spec['expected_shapes']}), jobs={len(job_ids)}")
        if t_info["size"] != spec["expected_images"]:
            raise RuntimeError(f"[{name}] image count mismatch: {t_info['size']} vs {spec['expected_images']}")
        if len(shapes) != spec["expected_shapes"]:
            raise RuntimeError(f"[{name}] shape count mismatch: {len(shapes)} vs {spec['expected_shapes']}")

        if name == "nc" and shapes:
            s0 = shapes[0]
            attrs_named = {attr_id_to_name.get(a["spec_id"], str(a["spec_id"])): a["value"] for a in s0.get("attributes", [])}
            print(f"  SAMPLE shape[0] attrs ({len(attrs_named)}): {attrs_named}")
            if len(attrs_named) != 7:
                raise RuntimeError(f"[nc] expected 7 attributes on shape[0], got {attrs_named}")

        summary.append((name, tid, t_info["size"], len(shapes), job_ids))

    print("\n=== ALL TASKS SEEDED ===")
    for name, tid, n_img, n_sh, job_ids in summary:
        print(f"  {name:<4} | task_id={tid:<2} | images={n_img:<4} | shapes={n_sh:<5} | jobs={len(job_ids):<2} | {base}/tasks/{tid}")


if __name__ == "__main__":
    main()
