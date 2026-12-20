import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from features import FEATURE_NAMES, extract_features  # noqa: E402
from growth_analysis import percentage_changes  # noqa: E402
from segmentation import DISC, PETALS, segment_flower  # noqa: E402

H, W = 480, 400
CX, CY, R_FLOWER, R_DISC = 200, 240, 120, 50


@pytest.fixture(scope="module")
def synthetic():
    """Green foliage background, yellow flower of radius 120 with a brown disc of radius 50."""
    rng = np.random.default_rng(0)
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = (60, 130, 50)
    img = np.clip(img + rng.normal(0, 8, img.shape), 0, 255).astype(np.uint8)
    cv2.circle(img, (CX, CY), R_FLOWER, (245, 200, 20), -1)
    cv2.circle(img, (CX, CY), R_DISC, (90, 55, 25), -1)
    mask = np.zeros((H, W), np.uint8)
    cv2.circle(mask, (CX, CY), R_FLOWER, PETALS, -1)
    cv2.circle(mask, (CX, CY), R_DISC, DISC, -1)
    return img, mask


def test_contract_keys_and_ranges(synthetic):
    img, mask = synthetic
    f = extract_features(img, mask)
    assert list(f) == FEATURE_NAMES
    for k in ("head_area_ratio", "petal_ratio", "disc_ratio", "yellow_ratio", "green_ratio", "brown_ratio",
              "circularity", "aspect_ratio", "solidity", "bloom_index"):
        assert 0 <= f[k] <= 1, k


def test_given_mask_geometry(synthetic):
    img, mask = synthetic
    f = extract_features(img, mask)
    assert f["head_area_ratio"] == pytest.approx(math.pi * R_FLOWER**2 / (H * W), rel=0.03)
    assert f["disc_ratio"] == pytest.approx((R_DISC / R_FLOWER) ** 2, rel=0.05)
    assert f["circularity"] > 0.85
    assert f["aspect_ratio"] > 0.97
    assert f["bloom_index"] == pytest.approx(1.0)
    assert f["wilting_index"] == pytest.approx(f["brown_ratio"] / (f["brown_ratio"] + f["yellow_ratio"]))


def test_fallback_segmentation_finds_parts(synthetic):
    img, truth = synthetic
    pred = segment_flower(img)
    assert pred.shape == truth.shape and pred.dtype == np.uint8
    inter = ((pred > 0) & (truth > 0)).sum()
    union = ((pred > 0) | (truth > 0)).sum()
    assert inter / union > 0.9
    disc_iou = ((pred == DISC) & (truth == DISC)).sum() / ((pred == DISC) | (truth == DISC)).sum()
    assert disc_iou > 0.8


def test_flip_invariance(synthetic):
    img, mask = synthetic
    a = extract_features(img, mask)
    b = extract_features(img[:, ::-1].copy(), mask[:, ::-1].copy())
    for k in FEATURE_NAMES:
        if a[k] is None:
            assert b[k] is None
        else:
            assert b[k] == pytest.approx(a[k], rel=0.02, abs=1e-3), k


def test_empty_mask_gives_nulls(synthetic):
    img, _ = synthetic
    f = extract_features(img, np.zeros((H, W), np.uint8))
    assert all(v is None for v in f.values())


def test_bad_masks_rejected(synthetic):
    img, mask = synthetic
    with pytest.raises(ValueError):
        extract_features(img, mask[:-1])
    with pytest.raises(ValueError):
        extract_features(img, np.full((H, W), 7, np.uint8))
    with pytest.raises(ValueError):
        extract_features(img.astype(np.float32), mask)


def test_qa_columns(synthetic):
    img, mask = synthetic
    f = extract_features(img, mask, with_qa=True)
    assert f["segmentation_source"] == "mask" and f["qa_flag"] == "" and f["border_contact"] == 0


def test_percentage_change_rules():
    rows = []
    for s, (circ, ratio) in enumerate([(0.5, 0.0), (0.6, 0.10), (0.9, 0.25), (0.9, 0.50), (0.45, 0.40)]):
        for feat in FEATURE_NAMES:
            rows.append({"stage_id": s, "feature": feat, "mean": circ if feat == "circularity" else ratio})
    pc = percentage_changes(pd.DataFrame(rows)).set_index(["feature", "from_stage", "to_stage"])
    # non-ratio feature: relative %
    assert pc.loc[("circularity", 0, 1), "reported_change"] == pytest.approx(20.0)
    assert pc.loc[("circularity", 0, 1), "reported_unit"] == "%"
    assert pc.loc[("circularity", 0, 4), "reported_change"] == pytest.approx(-10.0)
    # ratio feature: percentage points, and relative % is undefined from a zero baseline
    assert pc.loc[("yellow_ratio", 0, 1), "reported_change"] == pytest.approx(10.0)
    assert pc.loc[("yellow_ratio", 0, 1), "reported_unit"] == "pp"
    assert np.isnan(pc.loc[("yellow_ratio", 0, 1), "pct_change"])
    assert pc.loc[("yellow_ratio", 2, 3), "pct_change"] == pytest.approx(100.0)
