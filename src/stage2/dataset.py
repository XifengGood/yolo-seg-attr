"""Dataset loader with RAM image caching and balanced sampling weights."""
from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from src.stage2.crop import extract_rgbm_crop, imread_rgb_unicode
from src.stage2.schema import BINARY_ATTRS, MAT_TO_IDX, PKG_TO_IDX


def load_manifest(manifest_path: Path | str, split: str | None = None) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with Path(manifest_path).open("r", encoding="utf-8") as fin:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if split is None or rec.get("split") == split:
                records.append(rec)
    return records


def compute_sample_weights(records: list[dict[str, Any]], max_weight: float = 8.0) -> list[float]:
    """Gentle inverse-sqrt oversampling combining source balance and rare attributes."""
    src_cnt = Counter(r["source"] for r in records)
    max_src = max(src_cnt.values()) if src_cnt else 1

    pkg_cnt = Counter(r["attributes"]["package_type"] for r in records)
    mat_cnt = Counter(r["attributes"]["material_type"] for r in records)
    bin_cnt = {k: sum(1 for r in records if r["attributes"][k]) for k in BINARY_ATTRS}

    n_total = max(1, len(records))
    weights: list[float] = []
    for r in records:
        attrs = r["attributes"]
        # Source boost (capped at 2.5x so aq/cx aren't drowned out by nc)
        w_src = min(2.5, math.sqrt(max_src / max(1, src_cnt[r["source"]])))

        # Rare attribute factor (take max across attributes of this instance)
        rare_factors = [1.0]
        p_c = max(1, pkg_cnt[attrs["package_type"]])
        m_c = max(1, mat_cnt[attrs["material_type"]])
        if p_c < 0.1 * n_total:
            rare_factors.append(math.sqrt((0.15 * n_total) / p_c))
        if m_c < 0.1 * n_total:
            rare_factors.append(math.sqrt((0.15 * n_total) / m_c))
        for bk in ("damage", "deformed"):
            if attrs[bk]:
                b_c = max(1, bin_cnt[bk])
                rare_factors.append(math.sqrt((0.15 * n_total) / b_c))

        w = min(max_weight, w_src * max(rare_factors))
        weights.append(float(w))
    return weights


class Stage2RGBMDataset(Dataset):
    def __init__(
        self,
        records: list[dict[str, Any]],
        root_dir: Path | str,
        img_size: int = 224,
        context_scale: float = 1.45,
        augment: bool = False,
        cache_images: bool = True,
        seed: int = 42,
    ) -> None:
        self.records = records
        self.root_dir = Path(root_dir)
        self.img_size = img_size
        self.context_scale = context_scale
        self.augment = augment
        self.base_seed = seed
        self._img_cache: dict[str, np.ndarray] = {}

        if cache_images:
            unique_paths = sorted({r["image_path"] for r in records})
            for rel in unique_paths:
                self._img_cache[rel] = imread_rgb_unicode(self.root_dir / rel)

    def __len__(self) -> int:
        return len(self.records)

    def _get_image(self, rel_path: str) -> np.ndarray:
        if rel_path in self._img_cache:
            return self._img_cache[rel_path]
        return imread_rgb_unicode(self.root_dir / rel_path)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        img = self._get_image(rec["image_path"])
        rng = np.random.default_rng() if self.augment else None
        crop = extract_rgbm_crop(
            img_rgb=img,
            poly_xy=rec["polygon"],
            out_size=self.img_size,
            context_scale=self.context_scale,
            augment=self.augment,
            rng=rng,
        )
        attrs = rec["attributes"]
        return {
            "input": torch.from_numpy(crop),
            "package_type": torch.tensor(PKG_TO_IDX[attrs["package_type"]], dtype=torch.long),
            "material_type": torch.tensor(MAT_TO_IDX[attrs["material_type"]], dtype=torch.long),
            "occluded": torch.tensor(1.0 if attrs["occluded"] else 0.0, dtype=torch.float32),
            "damage": torch.tensor(1.0 if attrs["damage"] else 0.0, dtype=torch.float32),
            "deformed": torch.tensor(1.0 if attrs["deformed"] else 0.0, dtype=torch.float32),
            "idx": idx,
        }
