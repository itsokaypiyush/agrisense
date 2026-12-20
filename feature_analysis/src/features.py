"""Morphological, colour and texture features for one sunflower image.

Shared interface (see the team work-allocation document):
    extract_features(image, mask=None) -> dict[str, float | None]

* image: RGB uint8 array (H, W, 3).
* mask:  optional integer mask of the same H, W with 0 background, 1 bud/head tissue,
         2 petals, 3 disc (SegFormer output from advanced_ml/). When absent, the classical
         fallback in segmentation.py is used.
* Ratio features are in 0-1. A value that cannot be measured is None (written as an empty
  CSV cell), never a silent 0.

All measurements are normalised to the frame; the dataset has no scale reference, so
nothing here is a physical size.
"""
from __future__ import annotations

import math

import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops

from segmentation import BACKGROUND, DISC, HEAD, PETALS, WORK_SIZE, color_masks, segment_flower

# name -> (group, short description). Order is the CSV column order.
FEATURES: dict[str, tuple[str, str]] = {
    "head_area_ratio": ("shape", "head pixels / image pixels"),
    "head_diameter_ratio": ("shape", "equivalent head diameter / image diagonal"),
    "circularity": ("shape", "4*pi*area / perimeter^2 of the head outline (1 = circle)"),
    "aspect_ratio": ("shape", "minor / major axis of the fitted ellipse (1 = round)"),
    "solidity": ("shape", "head area / convex hull area (low = ragged, drooping or spread petals)"),
    "petal_ratio": ("structure", "petal pixels / head pixels"),
    "disc_ratio": ("structure", "disc pixels / head pixels"),
    "disc_to_flower_ratio": ("structure", "disc / (disc + petals); None when neither is visible"),
    "yellow_ratio": ("colour", "share of head pixels that are yellow"),
    "green_ratio": ("colour", "share of head pixels that are green"),
    "brown_ratio": ("colour", "share of head pixels that are brown, dark or dried"),
    "mean_hue": ("colour", "mean OpenCV hue of head pixels / 179"),
    "mean_saturation": ("colour", "mean saturation of head pixels / 255"),
    "mean_value": ("colour", "mean brightness of head pixels / 255"),
    "glcm_contrast": ("texture", "GLCM contrast inside the head (crop normalised to 96 px, 32 grey levels)"),
    "glcm_homogeneity": ("texture", "GLCM homogeneity inside the head"),
    "glcm_energy": ("texture", "GLCM energy inside the head"),
    "glcm_correlation": ("texture", "GLCM correlation inside the head"),
    "grey_entropy": ("texture", "Shannon entropy of head grey levels, bits (max 8)"),
    "bloom_index": ("composite", "(petals + disc) / head: how much of the head is open flower"),
    "wilting_index": ("composite", "brown / (yellow + brown) in the head; None when neither is present"),
}
FEATURE_NAMES = list(FEATURES)
QA_COLUMNS = ["segmentation_source", "border_contact", "qa_flag"]

MIN_HEAD_FRACTION = 0.01  # below this the head is a speck: flag it
MAX_BORDER_CONTACT = 0.5  # more than half the frame edge covered: head probably leaked into background
BORDER_INSET = 0.04
GLCM_LEVELS = 32
TEXTURE_SIZE = 96  # head crop is resized to this longest side before GLCM


def _work_scale(image: np.ndarray, mask: np.ndarray | None):
    hh, ww = image.shape[:2]
    scale = WORK_SIZE / max(hh, ww)
    if scale >= 1:
        return image, mask
    size = (round(ww * scale), round(hh * scale))
    image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    if mask is not None:
        mask = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
    return image, mask


def _ratio(num: float, den: float) -> float | None:
    return float(num / den) if den > 0 else None


def _shape(head: np.ndarray) -> dict[str, float | None]:
    hh, ww = head.shape
    out: dict[str, float | None] = {k: None for k in ("circularity", "aspect_ratio", "solidity")}
    area = float(head.sum())
    out["head_area_ratio"] = area / (hh * ww)
    out["head_diameter_ratio"] = math.sqrt(4 * area / math.pi) / math.hypot(hh, ww)
    contours, _ = cv2.findContours(head.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return out
    c = max(contours, key=cv2.contourArea)
    c_area = cv2.contourArea(c)
    perim = cv2.arcLength(c, closed=True)
    if perim > 0 and c_area > 0:
        out["circularity"] = min(1.0, 4 * math.pi * c_area / perim**2)
    hull_area = cv2.contourArea(cv2.convexHull(c))
    out["solidity"] = _ratio(c_area, hull_area)
    if len(c) >= 5:
        (_, _), axes, _ = cv2.fitEllipse(c)
        if max(axes) > 0:
            out["aspect_ratio"] = min(axes) / max(axes)
    return out


def _texture(gray: np.ndarray, head: np.ndarray) -> dict[str, float | None]:
    names = ("glcm_contrast", "glcm_homogeneity", "glcm_energy", "glcm_correlation", "grey_entropy")
    if head.sum() < 50:
        return dict.fromkeys(names)
    ys, xs = np.nonzero(head)
    crop = gray[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1]
    inside = head[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1]
    # normalise the head to a fixed size and smooth lightly, so texture describes the flower
    # surface rather than the photo's resolution or resampling noise
    ch, cw = crop.shape
    f = TEXTURE_SIZE / max(ch, cw)
    size = (max(1, round(cw * f)), max(1, round(ch * f)))
    crop = cv2.GaussianBlur(cv2.resize(crop, size, interpolation=cv2.INTER_AREA), (3, 3), 0.8)
    inside = cv2.resize(inside.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST).astype(bool)
    # levels 1..32 for head pixels, 0 for background; the 0 row/column is dropped so
    # background-to-head transitions do not count as texture
    q = (crop.astype(np.int32) * GLCM_LEVELS // 256 + 1).astype(np.uint8)
    q[~inside] = 0
    glcm = graycomatrix(q, distances=[1, 2], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                        levels=GLCM_LEVELS + 1, symmetric=True, normed=False)
    glcm = glcm[1:, 1:].astype(np.float64)
    sums = glcm.sum(axis=(0, 1), keepdims=True)
    if np.any(sums == 0):
        out = dict.fromkeys(names)
    else:
        glcm /= sums
        out = {f"glcm_{p}": float(graycoprops(glcm, p).mean())
               for p in ("contrast", "homogeneity", "energy", "correlation")}
    hist = np.bincount(gray[head], minlength=256).astype(np.float64)
    p = hist[hist > 0] / hist.sum()
    out["grey_entropy"] = float(-(p * np.log2(p)).sum())
    return out


def validate_mask(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    mask = np.asarray(mask)
    if mask.shape != shape:
        raise ValueError(f"mask shape {mask.shape} does not match image shape {shape}")
    if not np.issubdtype(mask.dtype, np.integer):
        raise ValueError("mask must be an integer array")
    bad = set(np.unique(mask).tolist()) - {BACKGROUND, HEAD, PETALS, DISC}
    if bad:
        raise ValueError(f"mask contains labels outside 0-3: {sorted(bad)}")
    return mask.astype(np.uint8)


def extract_features(image: np.ndarray, mask: np.ndarray | None = None, *, with_qa: bool = False,
                     return_mask: bool = False):
    """Return {feature_name: value or None}. See module docstring for the contract.

    with_qa adds segmentation_source, border_contact and qa_flag.
    return_mask also returns the (original-size) mask that was used.
    """
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("image must be an RGB uint8 array of shape (H, W, 3)")
    source = "mask"
    if mask is None:
        mask = segment_flower(image)
        source = "fallback"
    else:
        mask = validate_mask(mask, image.shape[:2])
    full_mask = mask

    img, mask = _work_scale(image, mask)
    head = mask > 0
    petals, disc = mask == PETALS, mask == DISC
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    colors = color_masks(hsv)

    n_head = float(head.sum())
    feats: dict[str, float | None] = dict.fromkeys(FEATURE_NAMES)
    if n_head > 0:
        feats.update(_shape(head))
        n_pet, n_disc = float(petals.sum()), float(disc.sum())
        feats["petal_ratio"] = n_pet / n_head
        feats["disc_ratio"] = n_disc / n_head
        feats["disc_to_flower_ratio"] = _ratio(n_disc, n_pet + n_disc)
        n_y, n_g, n_b = (float((colors[k] & head).sum()) for k in ("yellow", "green", "brown"))
        feats["yellow_ratio"], feats["green_ratio"], feats["brown_ratio"] = n_y / n_head, n_g / n_head, n_b / n_head
        feats["mean_hue"] = float(hsv[..., 0][head].mean() / 179)
        feats["mean_saturation"] = float(hsv[..., 1][head].mean() / 255)
        feats["mean_value"] = float(hsv[..., 2][head].mean() / 255)
        feats.update(_texture(gray, head))
        feats["bloom_index"] = (n_pet + n_disc) / n_head
        feats["wilting_index"] = _ratio(n_b, n_y + n_b) if (n_y + n_b) / n_head >= 0.02 else None

    result: dict = feats
    if with_qa:
        hh, ww = head.shape
        # ring just inside the frame: the fallback keeps a ~2 % band as hard background, so the
        # outermost pixels can never be head; contact is measured 4 % in from each edge instead
        i = max(1, round(BORDER_INSET * min(hh, ww)))
        edge = np.concatenate([head[i, i:ww - i], head[hh - 1 - i, i:ww - i],
                               head[i:hh - i, i], head[i:hh - i, ww - 1 - i]])
        border = float(edge.mean())
        flags = []
        if n_head < MIN_HEAD_FRACTION * hh * ww:
            flags.append("tiny_head")
        if border > MAX_BORDER_CONTACT:
            flags.append("border_leak")
        result = {**feats, "segmentation_source": source, "border_contact": border,
                  "qa_flag": ";".join(flags)}
    return (result, full_mask) if return_mask else result
