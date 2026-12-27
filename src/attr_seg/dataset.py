"""Attribute-aware YOLO segmentation dataset with Repeat Factor Sampling (RFS).

Trick for 100% alignment through Mosaic / MixUp / CopyPaste / RandomPerspective / Format:
  1. In `get_image_and_label(index)`, we pack `(cls, broken, roll)` into `label["cls"]` using an
     exact base-3 integer code:
         code = cls + 10 * (broken + 1) + 30 * (roll + 1)
     where broken, roll in {-1, 0, 1} (-1 = ignore). Max code is 84 (exact in float32).
  2. Every Ultralytics augmentation keeps `label["cls"]` strictly synchronized with `instances`.
  3. In `__getitem__(index)` right after `self.transforms`, we unpack `sample["cls"]` back into
     true class ids `0..4`, `sample["attrs"]` of shape `(N, 2)`, and fix `sample["sem_masks"] %= 10`.
"""
from __future__ import annotations

import math
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from ultralytics.data.dataset import YOLODataset

ATTR_NAMES = ("broken", "roll")
NUM_ATTRS = len(ATTR_NAMES)


def _attr_path_for_image(im_file: str) -> Path:
    p = Path(im_file)
    # data/yolo/images/{train,val}/xxx.jpg -> data/yolo/attrs/{train,val}/xxx.txt
    parts = list(p.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            parts[i] = "attrs"
            break
    return Path(*parts).with_suffix(".txt")


def _load_attrs(im_file: str, n_expected: int) -> np.ndarray:
    ap = _attr_path_for_image(im_file)
    if n_expected == 0 or not ap.exists():
        return np.zeros((n_expected, NUM_ATTRS), dtype=np.float32)
    lines = [ln.strip() for ln in ap.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(lines) != n_expected:
        raise ValueError(f"Attribute line count mismatch for {ap}: {len(lines)} vs {n_expected} labels")
    arr = np.array([[float(x) for x in ln.split()[:NUM_ATTRS]] for ln in lines], dtype=np.float32)
    return arr


class AttrYOLODataset(YOLODataset):
    """YOLODataset that loads per-instance attributes and optionally applies LVIS-style RFS."""

    def __init__(self, *args, rfs_t: float = 0.0, rfs_max: int = 5, **kwargs):
        self.rfs_t = float(rfs_t)
        self.rfs_max = int(rfs_max)
        super().__init__(*args, **kwargs)
        # Preload attributes aligned with self.labels
        self._attr_map: dict[str, np.ndarray] = {}
        for lb in self.labels:
            im_f = lb["im_file"]
            if im_f not in self._attr_map:
                self._attr_map[im_f] = _load_attrs(im_f, len(lb["cls"]))

        if self.augment and self.rfs_t > 0:
            self._apply_rfs()

    def _apply_rfs(self) -> None:
        """Duplicate image entries containing rare classes or positive attributes (LVIS RFS)."""
        n = len(self.labels)
        if n == 0:
            return
        cat_img_counts: Counter[str] = Counter()
        img_tags: list[set[str]] = []
        for lb in self.labels:
            tags: set[str] = set()
            for c in lb["cls"].reshape(-1).astype(int):
                tags.add(f"cls_{c}")
            attrs = self._attr_map[lb["im_file"]]
            for k, aname in enumerate(ATTR_NAMES):
                if len(attrs) and (attrs[:, k] > 0.5).any():
                    tags.add(f"attr_{aname}")
            img_tags.append(tags)
            for tg in tags:
                cat_img_counts[tg] += 1

        # r_c = max(1, sqrt(t / f_c))
        r_cat = {
            tg: max(1.0, math.sqrt(self.rfs_t / (cnt / n)))
            for tg, cnt in cat_img_counts.items()
        }
        new_im_files, new_labels = [], []
        for im_f, lb, tags in zip(self.im_files, self.labels, img_tags):
            r_i = min(self.rfs_max, math.ceil(max((r_cat[tg] for tg in tags), default=1.0)))
            for _ in range(r_i):
                new_im_files.append(im_f)
                new_labels.append(lb)
        self.im_files = new_im_files
        self.labels = new_labels
        self.ni = len(self.labels)
        self.ims = [None] * self.ni
        self.im_hw0 = [None] * self.ni
        self.im_hw = [None] * self.ni
        self.npy_files = [Path(f).with_suffix(".npy") for f in self.im_files]

    def get_image_and_label(self, index: int) -> dict[str, Any]:
        label = super().get_image_and_label(index)
        cls = label["cls"]
        if len(cls):
            attrs = self._attr_map[label["im_file"]]
            if len(attrs) != len(cls):
                # Fallback if label was filtered (e.g. tiling)
                attrs = np.zeros((len(cls), NUM_ATTRS), dtype=np.float32)
            # Pack (cls, broken, roll) into cls column: exact integer in [0, 84]
            code = cls.reshape(-1) + 10.0 * (attrs[:, 0] + 1.0) + 30.0 * (attrs[:, 1] + 1.0)
            label["cls"] = code.reshape(-1, 1).astype(np.float32)
        return label

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = super().__getitem__(index)
        cls_packed = sample["cls"]
        if len(cls_packed):
            code = cls_packed.reshape(-1).round().long()
            cls = (code % 10).float().unsqueeze(1)
            broken = (((code // 10) % 3) - 1).float().unsqueeze(1)
            roll = (((code // 30) % 3) - 1).float().unsqueeze(1)
            sample["cls"] = cls
            sample["attrs"] = torch.cat([broken, roll], dim=1)
        else:
            sample["cls"] = torch.zeros((0, 1), dtype=torch.float32)
            sample["attrs"] = torch.zeros((0, NUM_ATTRS), dtype=torch.float32)
        if "sem_masks" in sample:
            sample["sem_masks"] = (sample["sem_masks"].round().long() % 10).float()
        return sample

    @staticmethod
    def collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
        # Extract attrs before calling parent collate_fn so we concatenate them cleanly
        attrs = [b.pop("attrs") for b in batch]
        out = YOLODataset.collate_fn(batch)
        out["attrs"] = torch.cat(attrs, dim=0)
        return out
