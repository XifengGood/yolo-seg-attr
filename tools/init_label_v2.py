"""Build `data/v2_review/<name>/` lightweight V2 review datasets from CVAT 1.1 XML(s).

Default mode reads `data/cvat_prefill/{aq,cx,d3,nc}/annotations.xml` and hard-links the
original images under `raw/` (zero extra disk space) into:
  data/v2_review/<src>/images/train/*.jpg
  data/v2_review/<src>/labels/train/*.txt     (single-class `0 x1 y1 ...`)
  data/v2_review/<src>/v2_attrs/train/*.json  (aligned list of 7 V2 attributes)
  data/v2_review/<src>/data.yaml

Custom mode:
  .\\.env\\python.exe tools\\init_label_v2.py --xml data\\cvat_prefill\\nc\\vlm_pilot30.xml ^
      --img-dir raw\\nc-91张\\images\\Train --name nc_pilot30
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from cvat_io import BOOL_ATTRS, LABEL_NAME, SELECT_ATTRS, SOURCES, parse_bool  # noqa: E402


def link_or_copy(src: Path, dst: Path, copy: bool = False) -> None:
    if dst.exists():
        dst.unlink()
    if not copy:
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def resolve_raw_img_dir(src_key: str) -> Path:
    base = ROOT / SOURCES[src_key]
    dirs = list(base.rglob("images/Train"))
    if len(dirs) != 1:
        raise RuntimeError(f"[{src_key}] expected 1 images/Train dir under {base}, got {dirs}")
    return dirs[0]


def convert_one(xml_path: Path, img_dir: Path, out_dir: Path, split: str = "train", copy: bool = False) -> tuple[int, int]:
    for sub in ("images", "labels", "v2_attrs"):
        dd = out_dir / sub / split
        if dd.exists():
            shutil.rmtree(dd)
        dd.mkdir(parents=True, exist_ok=True)

    tree = ET.parse(str(xml_path))
    root = tree.getroot()
    n_imgs = 0
    n_insts = 0

    for img_el in root.findall("image"):
        fname = img_el.attrib["name"]
        src_img = img_dir / fname
        if not src_img.is_file():
            raise FileNotFoundError(f"Missing image {src_img}")
        w = float(img_el.attrib["width"])
        h = float(img_el.attrib["height"])
        link_or_copy(src_img, out_dir / "images" / split / fname, copy=copy)

        lab_lines: list[str] = []
        v2_rows: list[dict[str, Any]] = []
        for poly_el in img_el.findall("polygon"):
            if poly_el.attrib.get("label") != LABEL_NAME:
                continue
            pts_raw = poly_el.attrib.get("points", "").strip()
            pairs = [p.split(",") for p in pts_raw.split(";") if p.strip()]
            pts = np.array([[float(x), float(y)] for x, y in pairs], dtype=np.float64)
            if len(pts) < 3:
                continue
            pts[:, 0] = (pts[:, 0] / w).clip(0.0, 1.0)
            pts[:, 1] = (pts[:, 1] / h).clip(0.0, 1.0)
            lab_lines.append("0 " + " ".join(f"{v:.6f}" for v in pts.reshape(-1)))

            raw_attrs = {a.attrib["name"]: (a.text or "").strip() for a in poly_el.findall("attribute")}
            row: dict[str, Any] = {}
            for k, allowed in SELECT_ATTRS.items():
                val = raw_attrs.get(k, allowed[0])
                if val not in allowed:
                    raise ValueError(f"{fname}: invalid {k}={val!r}")
                row[k] = val
            for k in BOOL_ATTRS:
                row[k] = parse_bool(raw_attrs[k]) if k in raw_attrs else (k == "needs_review")
            v2_rows.append(row)

        stem = Path(fname).stem
        (out_dir / "labels" / split / f"{stem}.txt").write_text(
            "\n".join(lab_lines) + ("\n" if lab_lines else ""), encoding="utf-8"
        )
        (out_dir / "v2_attrs" / split / f"{stem}.json").write_text(
            json.dumps(v2_rows, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        n_imgs += 1
        n_insts += len(v2_rows)

    (out_dir / "data.yaml").write_text(
        f"path: {out_dir.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "nc: 1\n"
        "names:\n"
        "  0: package\n"
        "v2_attrs: true\n",
        encoding="utf-8",
    )
    return n_imgs, n_insts


def main() -> None:
    ap = argparse.ArgumentParser(description="Initialize lightweight tools/label V2 review datasets")
    ap.add_argument("--out-root", default=str(ROOT / "data" / "v2_review"))
    ap.add_argument("--xml", default="", help="Optional single CVAT 1.1 XML path (custom mode)")
    ap.add_argument("--img-dir", default="", help="Image directory for --xml custom mode")
    ap.add_argument("--name", default="", help="Target dataset folder name for --xml custom mode")
    ap.add_argument("--split", default="train")
    ap.add_argument("--copy", action="store_true", help="Copy images instead of hard-linking")
    args = ap.parse_args()

    out_root = Path(args.out_root)
    if args.xml:
        if not args.img_dir or not args.name:
            raise SystemExit("Custom mode requires --xml, --img-dir, and --name")
        ni, na = convert_one(Path(args.xml), Path(args.img_dir), out_root / args.name, args.split, args.copy)
        print(f"built {args.name:<12}: {ni:4d} images, {na:5d} instances -> {out_root / args.name}")
        return

    for src in SOURCES:
        xml_path = ROOT / "data" / "cvat_prefill" / src / "annotations.xml"
        img_dir = resolve_raw_img_dir(src)
        ni, na = convert_one(xml_path, img_dir, out_root / src, args.split, args.copy)
        print(f"built {src:<12}: {ni:4d} images, {na:5d} instances -> {out_root / src}")


if __name__ == "__main__":
    main()
