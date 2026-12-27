"""Build ROI-masked copy of data/yolo -> data/yolo_roi (exact same train/val split).

Rules (based on measured conveyor rail pixel boundaries):
  - d3_* and nc_* (1536x1280): mask x >= 1200 with neutral gray (114, 114, 114).
    Clips GT polygons to x <= 1200; drops rare outlier GT instances mostly outside x >= 1200.
  - aq_* (1440x1080): auto-detect the right-exposed viewpoint (red rail at x in [1110, 1190],
    mean(R - B) > 40) and mask x >= 1220 with neutral gray (114, 114, 114).
  - All other aq_* and cx_* images: untouched (hard-linked).

Usage:  .\\.env\\python.exe tools\\apply_roi_mask.py
"""
from __future__ import annotations

import os
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "yolo"
DST = ROOT / "data" / "yolo_roi"

FILL = (114, 114, 114)
D3_NC_XMAX = 1200
AQ_RIGHT_XMAX = 1220


def poly_area(xy: np.ndarray) -> float:
    x, y = xy[:, 0], xy[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))))


def is_aq_right_exposed(img_bgr: np.ndarray) -> bool:
    """Detect aq viewpoint whose right red rail sits at x in [1110, 1190] with floor exposed at x >= 1220."""
    strip = img_bgr[:, 1110:1190].astype(np.float32)
    rb_diff = float((strip[:, :, 2] - strip[:, :, 0]).mean())
    return rb_diff > 40.0


def clip_labels_to_xmax(lab_path: Path, attr_path: Path, xmax_norm: float) -> tuple[list[str], list[str], int]:
    ll = [ln.strip() for ln in lab_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    al = [ln.strip() for ln in attr_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(ll) == len(al), f"mismatch {lab_path}"
    new_l, new_a, dropped = [], [], 0
    for l_str, a_str in zip(ll, al):
        parts = l_str.split()
        cls = parts[0]
        pts = np.array(list(map(float, parts[1:])), dtype=np.float64).reshape(-1, 2)
        orig_area = max(poly_area(pts), 1e-9)
        pts_clipped = pts.copy()
        pts_clipped[:, 0] = np.minimum(pts_clipped[:, 0], xmax_norm)
        new_area = poly_area(pts_clipped)
        # Drop if >60% of instance was outside the ROI
        if new_area / orig_area < 0.4 or new_area < 1e-6:
            dropped += 1
            continue
        new_l.append(f"{cls} " + " ".join(f"{v:.6f}" for v in pts_clipped.reshape(-1)))
        new_a.append(a_str)
    return new_l, new_a, dropped


def link_or_copy(src: Path, dst: Path):
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main():
    for sub in ("images", "labels", "attrs"):
        for sp in ("train", "val"):
            dd = DST / sub / sp
            if dd.exists():
                shutil.rmtree(dd)
            dd.mkdir(parents=True)

    counts = Counter()
    dropped_insts = Counter()
    samples = {}

    for sp in ("train", "val"):
        for img_p in sorted((SRC / "images" / sp).glob("*.jpg")):
            src_tag = img_p.stem.split("_")[0]
            lab_p = SRC / "labels" / sp / (img_p.stem + ".txt")
            attr_p = SRC / "attrs" / sp / (img_p.stem + ".txt")
            dst_img = DST / "images" / sp / img_p.name
            dst_lab = DST / "labels" / sp / lab_p.name
            dst_attr = DST / "attrs" / sp / attr_p.name

            xmax = None
            if src_tag in ("d3", "nc"):
                xmax = D3_NC_XMAX
            elif src_tag == "aq":
                img = cv2.imread(str(img_p))
                if is_aq_right_exposed(img):
                    xmax = AQ_RIGHT_XMAX
            else:
                img = None

            if xmax is not None:
                if src_tag in ("d3", "nc"):
                    img = cv2.imread(str(img_p))
                h, w = img.shape[:2]
                img[:, xmax:] = FILL
                cv2.imwrite(str(dst_img), img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                new_l, new_a, drp = clip_labels_to_xmax(lab_p, attr_p, xmax / w)
                dst_lab.write_text("\n".join(new_l), encoding="utf-8")
                dst_attr.write_text("\n".join(new_a), encoding="utf-8")
                counts[f"{src_tag}_masked"] += 1
                dropped_insts[src_tag] += drp
                if src_tag not in samples and sp == "val":
                    samples[src_tag] = dst_img
            else:
                link_or_copy(img_p, dst_img)
                shutil.copy2(lab_p, dst_lab)
                shutil.copy2(attr_p, dst_attr)
                counts[f"{src_tag}_kept"] += 1

    yaml_text = (SRC / "data.yaml").read_text(encoding="utf-8").replace(SRC.as_posix(), DST.as_posix())
    (DST / "data.yaml").write_text(yaml_text, encoding="utf-8")

    print("=== ROI masking summary ===")
    for k, v in sorted(counts.items()):
        print(f"  {k:<14}: {v} images")
    print("  dropped outlier GT instances:", dict(dropped_insts))

    # Save visual check grid
    tiles = []
    for tag in ("d3", "nc", "aq"):
        p = samples.get(tag)
        if p and p.exists():
            im = cv2.resize(cv2.imread(str(p)), (640, 512))
            cv2.putText(im, f"{tag} masked: {p.name}", (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            tiles.append(im)
    if tiles:
        out_grid = r"C:\Users\wj253\.gemini\antigravity\brain\e376e8e6-794c-4f3c-b6e8-5bb8f5fff8b6\scratch\roi_masked_check.jpg"
        cv2.imwrite(out_grid, np.hstack(tiles))
        print("  saved check grid:", out_grid)


if __name__ == "__main__":
    main()
