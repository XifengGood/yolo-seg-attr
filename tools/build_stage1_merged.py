"""Merge reviewed `data/stage1_5src_cvat_roi` + `data/stage1_25x100_roi` into a
deduplicated Stage 1 single-class `package` dataset (`data/stage1_merged_roi`).

Deduplication rule:
  - Normalize original filename (strip source prefix + separators) to detect exact
    same source frames appearing in both datasets.
  - Always keep the human-reviewed `stage1_5src_cvat_roi` copy and drop the duplicate
    from `stage1_25x100_roi`, guaranteeing zero train/val leakage across splits.
"""
from __future__ import annotations

import os
import re
import shutil
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def norm_orig(fname: str) -> str:
    orig = fname.split("_", 1)[1] if "_" in fname else fname
    return re.sub(r"[-_:]", "", orig).lower()


def link_or_copy(src: Path, dst: Path) -> None:
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main() -> None:
    d_cvat = ROOT / "data" / "stage1_5src_cvat_roi"
    d_25 = ROOT / "data" / "stage1_25x100_roi"
    out_dir = ROOT / "data" / "stage1_merged_roi"

    if out_dir.exists():
        shutil.rmtree(out_dir)
    for sp in ("train", "val"):
        (out_dir / "images" / sp).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / sp).mkdir(parents=True, exist_ok=True)

    seen_norm: set[str] = set()
    img_cnt: Counter[str] = Counter()
    inst_cnt: Counter[str] = Counter()
    empty_cnt: Counter[str] = Counter()
    dropped_dup = 0

    def add_split(src_dir: Path, sp: str, dedupe: bool) -> None:
        nonlocal dropped_dup
        for img_p in sorted((src_dir / "images" / sp).glob("*.jpg")):
            nk = norm_orig(img_p.name)
            if dedupe and nk in seen_norm:
                dropped_dup += 1
                continue
            seen_norm.add(nk)

            lbl_p = src_dir / "labels" / sp / f"{img_p.stem}.txt"
            dst_img = out_dir / "images" / sp / img_p.name
            dst_lbl = out_dir / "labels" / sp / f"{img_p.stem}.txt"
            assert not dst_img.exists(), f"Filename collision: {dst_img.name}"

            link_or_copy(img_p, dst_img)
            if lbl_p.is_file():
                link_or_copy(lbl_p, dst_lbl)
                n_lines = sum(1 for l in lbl_p.read_text(encoding="utf-8").splitlines() if l.strip())
            else:
                dst_lbl.write_text("", encoding="utf-8")
                n_lines = 0

            img_cnt[sp] += 1
            inst_cnt[sp] += n_lines
            if n_lines == 0:
                empty_cnt[sp] += 1

    # 1) Add 100% of reviewed 5src_cvat first
    for sp in ("train", "val"):
        add_split(d_cvat, sp, dedupe=False)

    # 2) Add non-overlapping 25x100 images
    for sp in ("train", "val"):
        add_split(d_25, sp, dedupe=True)

    # Leakage assertion across train vs val on normalized original names
    tr_norms = {norm_orig(p.name) for p in (out_dir / "images" / "train").glob("*.jpg")}
    va_norms = {norm_orig(p.name) for p in (out_dir / "images" / "val").glob("*.jpg")}
    overlap = tr_norms & va_norms
    assert not overlap, f"Train/val overlap detected: {len(overlap)}!"

    data_yaml = (
        f"path: {out_dir.resolve().as_posix()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"nc: 1\n"
        f"names:\n"
        f"  0: package\n"
    )
    (out_dir / "data.yaml").write_text(data_yaml, encoding="utf-8")

    print(f"Built merged Stage 1 dataset -> {out_dir}")
    print(f"  Dropped exact duplicates from 25x100: {dropped_dup}")
    print(f"  train: {img_cnt['train']} imgs ({empty_cnt['train']} empty), {inst_cnt['train']} polygons")
    print(f"  val  : {img_cnt['val']} imgs ({empty_cnt['val']} empty), {inst_cnt['val']} polygons")
    print(f"  TOTAL: {img_cnt['train'] + img_cnt['val']} imgs, {inst_cnt['train'] + inst_cnt['val']} polygons (train/val overlap=0)")


if __name__ == "__main__":
    main()
