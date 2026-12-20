"""Measurement stability: rerun the full pipeline (fallback segmentation + features) on
horizontally flipped and 75 %-downscaled copies of the audit images and compare with the originals.

    python feature_analysis/src/validate_stability.py --data-root <DATA>

Writes results/validation/stability.csv: per feature and perturbation, the median absolute
difference and the median absolute difference divided by the feature's between-stage spread
(std of the five stage means). A ratio well below 1 means the perturbation moves a measurement
far less than the growth stages do.
"""
from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import FEATURE_NAMES, extract_features  # noqa: E402
from run_extraction import load_rgb  # noqa: E402

MODULE = Path(__file__).resolve().parents[1]


def _variants(args):
    image_id, root = args
    rgb = load_rgb(Path(root) / image_id)
    h, w = rgb.shape[:2]
    small = cv2.resize(rgb, (round(w * 0.75), round(h * 0.75)), interpolation=cv2.INTER_AREA)
    return image_id, {"original": extract_features(rgb), "hflip": extract_features(rgb[:, ::-1].copy()),
                      "scale_0.75": extract_features(small)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=os.environ.get("SUNFLOWER_DATA"), required="SUNFLOWER_DATA" not in os.environ)
    ap.add_argument("--audit", default=str(MODULE / "results/validation/visual_audit.csv"))
    ap.add_argument("--stats", default=str(MODULE / "results/stage_statistics.csv"))
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)

    ids = pd.read_csv(a.audit).image_id.tolist()
    with ProcessPoolExecutor(a.workers) as ex:
        res = dict(ex.map(_variants, [(i, a.data_root) for i in ids]))
    spread = pd.read_csv(a.stats).groupby("feature")["mean"].std()
    rows = []
    for pert in ("hflip", "scale_0.75"):
        for f in FEATURE_NAMES:
            d = [abs(r[pert][f] - r["original"][f]) for r in res.values()
                 if r[pert][f] is not None and r["original"][f] is not None]
            med = float(np.median(d)) if d else np.nan
            rows.append({"perturbation": pert, "feature": f, "n": len(d), "median_abs_diff": med,
                         "between_stage_spread": spread[f], "diff_to_spread": med / spread[f]})
    out = pd.DataFrame(rows)
    path = MODULE / "results/validation/stability.csv"
    out.to_csv(path, index=False, float_format="%.4g")
    print(out.pivot(index="feature", columns="perturbation", values="diff_to_spread").round(3).to_string())


if __name__ == "__main__":
    main()
