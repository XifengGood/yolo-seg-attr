"""Canonical schema and normalization constants for Stage 2 attributes."""
from __future__ import annotations

PACKAGE_TYPES: tuple[str, ...] = ("box", "bag", "mail", "cylindrical", "irregular")
MATERIAL_TYPES: tuple[str, ...] = (
    "paper",
    "cardboard",
    "plastic",
    "bubble",
    "foam",
    "vacuum",
    "other",
)
BINARY_ATTRS: tuple[str, ...] = ("occluded", "damage", "deformed")

PKG_TO_IDX: dict[str, int] = {k: i for i, k in enumerate(PACKAGE_TYPES)}
MAT_TO_IDX: dict[str, int] = {k: i for i, k in enumerate(MATERIAL_TYPES)}

NUM_PKG = len(PACKAGE_TYPES)   # 5
NUM_MAT = len(MATERIAL_TYPES)  # 7
NUM_BIN = len(BINARY_ATTRS)    # 3
OUTPUT_DIM = NUM_PKG + NUM_MAT + NUM_BIN  # 15

# Logit slice indices inside concatenated (B, 15) output tensor
PKG_SLICE = slice(0, NUM_PKG)
MAT_SLICE = slice(NUM_PKG, NUM_PKG + NUM_MAT)
OCC_IDX = NUM_PKG + NUM_MAT
DMG_IDX = NUM_PKG + NUM_MAT + 1
DEF_IDX = NUM_PKG + NUM_MAT + 2

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)
