"""Unicode-safe image loading and 4-channel RGBM instance crop extraction."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.stage2.schema import IMAGENET_MEAN, IMAGENET_STD

_MEAN = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(3, 1, 1)
_STD = np.array(IMAGENET_STD, dtype=np.float32).reshape(3, 1, 1)


def imread_rgb_unicode(path: Path | str) -> np.ndarray:
    """Read an image from a path (supporting non-ASCII Windows paths) as RGB uint8."""
    buf = np.fromfile(str(path), dtype=np.uint8)
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"Failed to read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def extract_rgbm_crop(
    img_rgb: np.ndarray,
    poly_xy: np.ndarray,
    out_size: int = 224,
    context_scale: float = 1.45,
    augment: bool = False,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Extract an aspect-ratio-preserving square RGBM crop (4, out_size, out_size) float32.

    RGB channels (0..2) are ImageNet-normalized; mask channel (3) is in [0.0, 1.0].
    """
    if rng is None:
        rng = np.random.default_rng()

    h_img, w_img = img_rgb.shape[:2]
    pts = np.asarray(poly_xy, dtype=np.float32).reshape(-1, 2)
    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0)
    bw = max(float(x1 - x0), 1.0)
    bh = max(float(y1 - y0), 1.0)
    cx = 0.5 * float(x0 + x1)
    cy = 0.5 * float(y0 + y1)

    scale = context_scale
    if augment:
        scale *= float(rng.uniform(0.86, 1.16))
    side = max(bw, bh) * scale
    side = max(side, 8.0)

    if augment:
        cx += float(rng.uniform(-0.06, 0.06)) * side
        cy += float(rng.uniform(-0.06, 0.06)) * side

    half = 0.5 * side
    sx0 = int(np.floor(cx - half))
    sy0 = int(np.floor(cy - half))
    crop_side = max(int(np.ceil(side)), 2)
    sx1 = sx0 + crop_side
    sy1 = sy0 + crop_side

    # Pad with black border if square extends outside image bounds
    pad_l = max(0, -sx0)
    pad_t = max(0, -sy0)
    pad_r = max(0, sx1 - w_img)
    pad_b = max(0, sy1 - h_img)

    ix0 = max(0, sx0)
    iy0 = max(0, sy0)
    ix1 = min(w_img, sx1)
    iy1 = min(h_img, sy1)

    crop = img_rgb[iy0:iy1, ix0:ix1]
    if pad_l or pad_t or pad_r or pad_b:
        crop = cv2.copyMakeBorder(
            crop, pad_t, pad_b, pad_l, pad_r, borderType=cv2.BORDER_CONSTANT, value=(0, 0, 0)
        )

    rgb_res = cv2.resize(crop, (out_size, out_size), interpolation=cv2.INTER_LINEAR)

    # Transform polygon into resized crop space
    local_pts = pts.copy()
    local_pts[:, 0] = (local_pts[:, 0] - float(sx0)) * (out_size / float(crop.shape[1]))
    local_pts[:, 1] = (local_pts[:, 1] - float(sy0)) * (out_size / float(crop.shape[0]))
    mask = np.zeros((out_size, out_size), dtype=np.uint8)
    cv2.fillPoly(mask, [np.round(local_pts).astype(np.int32)], 255)

    if augment:
        # Joint geometric augmentations (RGB + Mask)
        if rng.random() < 0.5:
            rgb_res = np.ascontiguousarray(rgb_res[:, ::-1, :])
            mask = np.ascontiguousarray(mask[:, ::-1])
        if rng.random() < 0.5:
            rgb_res = np.ascontiguousarray(rgb_res[::-1, :, :])
            mask = np.ascontiguousarray(mask[::-1, :])
        k = int(rng.integers(0, 4))
        if k:
            rgb_res = np.ascontiguousarray(np.rot90(rgb_res, k=k, axes=(0, 1)))
            mask = np.ascontiguousarray(np.rot90(mask, k=k, axes=(0, 1)))
        if rng.random() < 0.5:
            angle = float(rng.uniform(-15.0, 15.0))
            mat = cv2.getRotationMatrix2D((out_size * 0.5, out_size * 0.5), angle, 1.0)
            rgb_res = cv2.warpAffine(
                rgb_res, mat, (out_size, out_size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0)
            )
            mask = cv2.warpAffine(
                mask, mat, (out_size, out_size), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0
            )

        # Photometric jitter (RGB only)
        alpha = float(rng.uniform(0.85, 1.15))  # contrast
        beta = float(rng.uniform(-0.15, 0.15)) * 255.0  # brightness
        rgb_f = np.clip(rgb_res.astype(np.float32) * alpha + beta, 0.0, 255.0)
        rgb_res = rgb_f.astype(np.uint8)
        if rng.random() < 0.6:
            hsv = cv2.cvtColor(rgb_res, cv2.COLOR_RGB2HSV).astype(np.float32)
            hsv[:, :, 0] = (hsv[:, :, 0] + float(rng.uniform(-6.0, 6.0))) % 180.0
            hsv[:, :, 1] = np.clip(hsv[:, :, 1] * float(rng.uniform(0.82, 1.18)), 0.0, 255.0)
            rgb_res = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)

        # Mask jitter (simulate Stage-1 predicted mask imperfections)
        if rng.random() < 0.4:
            ksize = int(rng.choice([3, 5]))
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
            if rng.random() < 0.5:
                mask = cv2.dilate(mask, kernel, iterations=1)
            else:
                mask = cv2.erode(mask, kernel, iterations=1)
        if rng.random() < 0.25:
            sigma = float(rng.uniform(0.8, 1.5))
            mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=sigma)

    rgb_norm = (rgb_res.transpose(2, 0, 1).astype(np.float32) / 255.0 - _MEAN) / _STD
    mask_f = (mask.astype(np.float32) / 255.0)[None, :, :]
    return np.concatenate([rgb_norm, mask_f], axis=0).astype(np.float32)
