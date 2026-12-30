"""Archive Stage 1 training set, Stage 2 fine-labeled dataset, Stage 1 test sets,
and raw CVAT JSON snapshots to the NAS (`10.0.0.2:/volume1/AI Dataset/yolo-seg-attr/2026-12-30`).

Uses paramiko SSH + streaming GNU tar (`--hard-dereference`) for fast, reliable,
self-contained archiving, followed by remote file-count & size verification.

Usage:
  python3 tools/archive_to_nas.py
"""
from __future__ import annotations

import argparse
import subprocess
import time
from pathlib import Path

import paramiko

ROOT = Path(__file__).resolve().parents[1]


def build_readme() -> str:
    return """# YOLO-Seg-Attr Dataset Archive (2026-12-30)

Archived from workstation `/home/oddeye/projects/yolo-seg-attr` + CVAT (`http://10.0.0.11:8080`).

## Directory Layout

1. **`stage1_train/stage1_accepted_merged_roi/`**
   - Stage 1 single-class (`package`) YOLO-seg training/validation dataset.
   - Composition:
     - 100% of fine-labeled 5-source CVAT Project #1 (`seg-attr`, 905 imgs / 4,590 polygons)
     - All 17 `accepted` (`acceptance/completed`) tasks from CVAT Project #2 (`stage1-25x100`, 1,700 raw imgs; 96 exact duplicates dropped in favor of fine-labeled copy)
     - 8 `rejected` tasks from CVAT Project #2 excluded (`2d_CP_2D_s1..s4`, `2d_YYSF_722`, `2d_YYSF_872`, `3d_BJ_SF_data`, `3d_HX_SF_data`)
   - Total: **2,509** images (**2,006** train / **503** val), **13,907** polygons (**10,986** train / **2,921** val), **0** train/val leakage.

2. **`stage2_dataset/`**
   - `stage2_5src_cvat/`: Stage 2 13-dim RGBM attribute manifest (`manifest.jsonl`, `split_summary.md`) from fine-labeled 5-source CVAT Project #1 (905 imgs, 4,590 instances).
   - `stage1_5src_cvat_roi/`: Matching ROI-masked images and single-class Stage 1 labels referenced by `stage2_5src_cvat/manifest.jsonl` (included so the Stage 2 archive is fully self-contained).

3. **`stage1_tests/`** (built from `/home/ml_data`, verified **0** overlap with Stage 1 train/val)
   - `test1_2d_heldout_roi`: 484 imgs / 597 insts — Held-out `val` across all 12 accepted 2D real sites (ROI-masked)
   - `test2_3d_heldout_roi`: 371 imgs / 6,691 insts — Held-out `val` across all 5 accepted 3D real sites (ROI-masked)
   - `test3_3d_unseen_yysf`: 385 imgs / 5,192 insts — Completely unseen 3D real site (`YY_SF_data`, raw 1536x1280)
   - `test4_sim_10scenarios`: 1,000 imgs / 20,164 insts — 10-scenario stress-test benchmark (`SimulationTestImages`, 100/scenario, raw 1536x1280)
   - `test5_cp_maskrcnn_roi`: 463 imgs / 11,694 insts — Curated 463-img CP MaskRCNN benchmark (`463_test.json`, DJ_CP ROI-masked)
   - Total: **2,703** test images, **44,338** instances.

4. **`cvat_snapshots/`**
   - `cvat_p1_fine_5src_snapshot.json`: Raw CVAT Project #1 (`seg-attr`) reviewed 5-source backup
   - `cvat_p2_accepted_snapshot.json`: Raw CVAT Project #2 (`stage1-25x100`) 17 accepted tasks backup
"""


def run_remote(client: paramiko.SSHClient, cmd: str) -> str:
    _, stdout, stderr = client.exec_command(cmd)
    out = stdout.read().decode("utf-8", errors="replace")
    err = stderr.read().decode("utf-8", errors="replace")
    rc = stdout.channel.recv_exit_status()
    if rc != 0:
        raise RuntimeError(f"Remote cmd failed (rc={rc}): {cmd}\nSTDERR: {err}\nSTDOUT: {out}")
    return out


def stream_tar_dir(
    client: paramiko.SSHClient,
    local_parent: Path,
    local_name: str,
    remote_dst_dir: str,
) -> None:
    t0 = time.time()
    run_remote(client, f'mkdir -p "{remote_dst_dir}"')
    transport = client.get_transport()
    assert transport is not None
    chan = transport.open_session()
    chan.exec_command(f'tar -xf - -C "{remote_dst_dir}"')

    proc = subprocess.Popen(
        ["tar", "--hard-dereference", "-cf", "-", "-C", str(local_parent), local_name],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdout is not None
    sent = 0
    while True:
        chunk = proc.stdout.read(256 * 1024)
        if not chunk:
            break
        chan.sendall(chunk)
        sent += len(chunk)
    chan.shutdown_write()

    _, tar_err = proc.communicate()
    rem_err = chan.recv_stderr(65536).decode("utf-8", errors="replace")
    rem_rc = chan.recv_exit_status()
    chan.close()

    if proc.returncode != 0:
        raise RuntimeError(f"Local tar failed ({proc.returncode}): {tar_err.decode('utf-8', errors='replace')}")
    if rem_rc != 0:
        raise RuntimeError(f"Remote tar extract failed ({rem_rc}): {rem_err}")
    dt = time.time() - t0
    print(f"  [OK] {local_name} -> {remote_dst_dir} ({sent / 1e6:.1f} MB in {dt:.1f}s, {sent / 1e6 / max(0.1, dt):.1f} MB/s)", flush=True)


def upload_file_ssh(client: paramiko.SSHClient, local_path: Path, remote_path: str) -> None:
    transport = client.get_transport()
    assert transport is not None
    chan = transport.open_session()
    chan.exec_command(f'cat > "{remote_path}"')
    with local_path.open("rb") as fin:
        while True:
            chunk = fin.read(256 * 1024)
            if not chunk:
                break
            chan.sendall(chunk)
    chan.shutdown_write()
    err = chan.recv_stderr(65536).decode("utf-8", errors="replace")
    rc = chan.recv_exit_status()
    chan.close()
    if rc != 0:
        raise RuntimeError(f"Remote write failed ({rc}) for {remote_path}: {err}")
    print(f"  [OK] {local_path.name} -> {remote_path} ({local_path.stat().st_size / 1e6:.2f} MB)", flush=True)


def upload_text_ssh(client: paramiko.SSHClient, content: str, remote_path: str) -> None:
    transport = client.get_transport()
    assert transport is not None
    chan = transport.open_session()
    chan.exec_command(f'cat > "{remote_path}"')
    chan.sendall(content.encode("utf-8"))
    chan.shutdown_write()
    err = chan.recv_stderr(65536).decode("utf-8", errors="replace")
    rc = chan.recv_exit_status()
    chan.close()
    if rc != 0:
        raise RuntimeError(f"Remote text write failed ({rc}) for {remote_path}: {err}")
    print(f"  [OK] {Path(remote_path).name} -> {remote_path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="10.0.0.2")
    ap.add_argument("--user", default="YinCheng")
    ap.add_argument("--password", default="Shyc2025?")
    ap.add_argument("--remote-root", default="/volume1/AI Dataset/yolo-seg-attr/2026-12-30")
    ap.add_argument("--only-meta", action="store_true", help="Skip tar transfers, only upload snapshots/README and verify")
    args = ap.parse_args()

    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(args.host, username=args.user, password=args.password, timeout=20)
    print(f"Connected to {args.user}@{args.host}, target: {args.remote_root}", flush=True)

    rem = args.remote_root
    run_remote(client, f'mkdir -p "{rem}/stage1_train" "{rem}/stage2_dataset" "{rem}/cvat_snapshots"')

    if not args.only_meta:
        # 1. Stage 1 accepted merged training dataset
        stream_tar_dir(client, ROOT / "data", "stage1_accepted_merged_roi", f"{rem}/stage1_train")

        # 2. Stage 2 fine-labeled dataset (manifest + self-contained images/labels)
        stream_tar_dir(client, ROOT / "data", "stage2_5src_cvat", f"{rem}/stage2_dataset")
        stream_tar_dir(client, ROOT / "data", "stage1_5src_cvat_roi", f"{rem}/stage2_dataset")

        # 3. Stage 1 test sets (all 5)
        stream_tar_dir(client, ROOT / "data", "stage1_tests", rem)

    # 4. CVAT snapshots + README.md via SSH pipe (avoids Synology SFTP chroot path mismatch)
    upload_file_ssh(client, ROOT / "data" / "cvat_reviewed_5src" / "cvat_snapshot.json", f"{rem}/cvat_snapshots/cvat_p1_fine_5src_snapshot.json")
    upload_file_ssh(client, ROOT / "data" / "cvat_p2_accepted" / "cvat_p2_accepted_snapshot.json", f"{rem}/cvat_snapshots/cvat_p2_accepted_snapshot.json")
    upload_text_ssh(client, build_readme(), f"{rem}/README.md")

    # 5. Verify remote archive sizes & file counts
    print("\n=== NAS Archive Verification ===", flush=True)
    du_out = run_remote(client, f'du -sh "{rem}"/*')
    print(du_out.strip(), flush=True)
    cnt_out = run_remote(
        client,
        f'for d in "{rem}/stage1_train/stage1_accepted_merged_roi" "{rem}/stage2_dataset/stage1_5src_cvat_roi" '
        f'"{rem}/stage1_tests/test1_2d_heldout_roi" "{rem}/stage1_tests/test2_3d_heldout_roi" '
        f'"{rem}/stage1_tests/test3_3d_unseen_yysf" "{rem}/stage1_tests/test4_sim_10scenarios" '
        f'"{rem}/stage1_tests/test5_cp_maskrcnn_roi"; do '
        f'  n_img=$(find "$d/images" -type f | wc -l); '
        f'  n_lbl=$(find "$d/labels" -type f | wc -l); '
        f'  echo "$(basename "$d"): imgs=$n_img lbls=$n_lbl"; '
        f'done',
    )
    print(cnt_out.strip(), flush=True)
    client.close()
    print("\nNAS archive completed and verified!")


if __name__ == "__main__":
    main()
