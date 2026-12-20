"""Classical fallback segmentation for sunflower images.

Produces the shared mask contract (same height/width as the input, uint8):
    0 background, 1 bud/head tissue, 2 petals, 3 disc

Used when no SegFormer mask from advanced_ml/ is supplied. It is an approximation:
the head is found with GrabCut seeded at the image centre (photos in this dataset are
subject-centred), then split into petals and disc with HSV colour rules.
"""
from __future__ import annotations

import cv2
import numpy as np

BACKGROUND, HEAD, PETALS, DISC = 0, 1, 2, 3
WORK_SIZE = 320  # longest side used internally; the mask is resized back to the input size

# OpenCV HSV: H 0-179, S and V 0-255
YELLOW = dict(h=(14, 32), s_min=110, v_min=130)
GREEN = dict(h=(36, 90), s_min=40, v_min=40)


def color_masks(hsv: np.ndarray) -> dict[str, np.ndarray]:
    """Boolean yellow / green / brown masks for an HSV image (OpenCV ranges)."""
    h, s, v = (hsv[..., i].astype(np.int16) for i in range(3))
    yellow = (h >= YELLOW["h"][0]) & (h <= YELLOW["h"][1]) & (s >= YELLOW["s_min"]) & (v >= YELLOW["v_min"])
    green = (h >= GREEN["h"][0]) & (h <= GREEN["h"][1]) & (s >= GREEN["s_min"]) & (v >= GREEN["v_min"]) & ~yellow
    # brown: dark warm tones, desaturated dried tissue, or near-black disc/seed regions
    warm = (h <= 30) | (h >= 150)
    brown = ((warm & (s >= 25) & (v < 140)) | (v < 60)) & ~yellow & ~green
    return {"yellow": yellow, "green": green, "brown": brown}


def _resize_long(img: np.ndarray, size: int) -> np.ndarray:
    hh, ww = img.shape[:2]
    scale = size / max(hh, ww)
    if scale >= 1:
        return img
    return cv2.resize(img, (round(ww * scale), round(hh * scale)), interpolation=cv2.INTER_AREA)


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    m = mask.astype(np.uint8)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(m)
    cv2.drawContours(out, contours, -1, 1, thickness=cv2.FILLED)
    return out.astype(bool)


def _central_component(mask: np.ndarray) -> np.ndarray:
    """Keep the connected component that best combines size and closeness to the centre."""
    n, labels, stats, cents = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return np.zeros_like(mask, dtype=bool)
    hh, ww = mask.shape
    centre = np.array([ww / 2, hh / 2])
    diag = np.hypot(ww, hh)
    best, best_score = 0, -1.0
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        dist = np.linalg.norm(cents[i] - centre) / diag
        score = area * (1.0 - dist) ** 2
        if score > best_score:
            best, best_score = i, score
    return labels == best


def segment_flower(image_rgb: np.ndarray, iterations: int = 5) -> np.ndarray:
    """Return the 0-3 integer mask (original size) for an RGB uint8 image."""
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError("expected an RGB image of shape (H, W, 3)")
    full_h, full_w = image_rgb.shape[:2]
    small = _resize_long(image_rgb, WORK_SIZE)
    hh, ww = small.shape[:2]
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    colors = color_masks(hsv)

    yy, xx = np.mgrid[0:hh, 0:ww]
    # normalised elliptical distance from the image centre (1.0 = touches the frame edge)
    r = np.hypot((xx - ww / 2) / (ww / 2), (yy - hh / 2) / (hh / 2))

    gc = np.full((hh, ww), cv2.GC_PR_BGD, np.uint8)
    gc[r < 0.6] = cv2.GC_PR_FGD
    border = max(2, round(0.02 * min(hh, ww)))
    edge = np.zeros((hh, ww), bool)
    edge[:border], edge[-border:], edge[:, :border], edge[:, -border:] = True, True, True, True
    gc[edge] = cv2.GC_BGD
    # yellow connected to the centre is almost certainly the subject's petals
    central_yellow = _central_component(colors["yellow"] & (r < 0.9))
    gc[central_yellow & ~edge] = cv2.GC_FGD
    gc[r < 0.12] = cv2.GC_FGD  # the subject sits at the centre of the frame

    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    bgr = cv2.cvtColor(small, cv2.COLOR_RGB2BGR)
    cv2.grabCut(bgr, gc, None, bgd, fgd, iterations, cv2.GC_INIT_WITH_MASK)
    fg = (gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fg = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN, k).astype(bool)
    head = _fill_holes(_central_component(fg))

    petals = head & colors["yellow"]
    petals = cv2.morphologyEx(petals.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
    # disc 1: the non-petal hole enclosed by the petal ring
    ring = cv2.morphologyEx(petals.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    enclosed = _fill_holes(ring) & ~petals & head
    # disc 2: brown/dark tissue (wilted heads have little or no petal ring)
    disc = enclosed | (head & colors["brown"])
    disc = cv2.morphologyEx(disc.astype(np.uint8), cv2.MORPH_OPEN, k).astype(bool)
    disc = _fill_holes(_central_component(disc)) & head & ~petals if disc.any() else disc
    # ignore specks: a disc under 1 % of the head is noise, not a structure
    if disc.sum() < 0.01 * max(head.sum(), 1):
        disc[:] = False

    mask = np.zeros((hh, ww), np.uint8)
    mask[head] = HEAD
    mask[petals] = PETALS
    mask[disc] = DISC
    if (hh, ww) != (full_h, full_w):
        mask = cv2.resize(mask, (full_w, full_h), interpolation=cv2.INTER_NEAREST)
    return mask


def overlay(image_rgb: np.ndarray, mask: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """RGB visualisation: head blue, petals red, disc magenta, background dimmed."""
    colors = np.array([[0, 0, 0], [40, 120, 255], [255, 40, 40], [255, 0, 255]], np.uint8)
    out = image_rgb.astype(np.float32)
    tint = colors[mask].astype(np.float32)
    fgm = mask > 0
    out[fgm] = (1 - alpha) * out[fgm] + alpha * tint[fgm]
    out[~fgm] *= 0.35
    contours, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = out.astype(np.uint8)
    cv2.drawContours(out, contours, -1, (255, 255, 255), 2)
    return out
