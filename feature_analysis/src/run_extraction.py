"""Extract features for every usable original image in the shared split manifest.

Usage (from the repository root):
    python feature_analysis/src/run_extraction.py --data-root <dir containing "Sunflower Stage Original/">
    python feature_analysis/src/run_extraction.py --data-root ... --mask-dir <SegFormer masks>

The manifest's image_id is the path inside the original archive, e.g.
"Sunflower Stage Original/Stage1 (Young_Bud)/Young_Bud_1.jpg". Masks, when given, are read from
<mask-dir>/<image_id with .png extension> as single-channel PNGs holding labels 0-3; images without a
mask fall back to the classical segmentation, and the segmentation_source column records which was used.
Rows the manifest marks as duplicate are skipped.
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
from features import FEATURE_NAMES, QA_COLUMNS, extract_features  # noqa: E402
from segmentation import overlay  # noqa: E402

MODULE = Path(__file__).resolve().parents[1]
REPO = MODULE.parent
DEFAULT_MANIFEST = REPO / "baseline_ml/shared/split_manifest_70_15_15.csv"
STAGE_NAMES = {0: "Young_Bud", 1: "Mature_Bud", 2: "Early_Bloom", 3: "Full_Bloom", 4: "Wilted"}


def load_rgb(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise OSError(f"cannot read {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _one(args):
    image_id, data_root, mask_dir, overlay_dir = args
    rgb = load_rgb(Path(data_root) / image_id)
    mask = None
    if mask_dir:
        mp = Path(mask_dir) / Path(image_id).with_suffix(".png")
        if mp.exists():
            mask = cv2.imread(str(mp), cv2.IMREAD_UNCHANGED)
    feats, used = extract_features(rgb, mask, with_qa=True, return_mask=True)
    if overlay_dir:
        out = Path(overlay_dir) / Path(image_id).with_suffix(".jpg")
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), cv2.cvtColor(overlay(rgb, used), cv2.COLOR_RGB2BGR))
    return image_id, feats


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default=os.environ.get("SUNFLOWER_DATA"), required="SUNFLOWER_DATA" not in os.environ,
                    help="folder holding 'Sunflower Stage Original/' (or set SUNFLOWER_DATA)")
    ap.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    ap.add_argument("--mask-dir", default=None, help="optional SegFormer masks (PNG, labels 0-3)")
    ap.add_argument("--output", default=str(MODULE / "results/sunflower_features.csv"))
    ap.add_argument("--overlay-dir", default=None, help="optionally write segmentation overlays here")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)

    man = pd.read_csv(a.manifest, keep_default_na=False)
    man = man[man.split != "duplicate"].reset_index(drop=True)
    jobs = [(i, a.data_root, a.mask_dir, a.overlay_dir) for i in man.image_id]
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        results = dict(ex.map(_one, jobs, chunksize=8))

    rows = []
    for r in man.itertuples():
        f = results[r.image_id]
        rows.append({"image_id": r.image_id, "split": r.split, "stage_id": int(r.class_id),
                     "stage_name": STAGE_NAMES[int(r.class_id)], **{k: f[k] for k in FEATURE_NAMES + QA_COLUMNS}})
    df = pd.DataFrame(rows)
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.output, index=False, float_format="%.6g")
    flagged = (df.qa_flag != "").sum()
    print(f"wrote {len(df)} rows to {a.output}; {flagged} QA-flagged; sources: {df.segmentation_source.value_counts().to_dict()}")


if __name__ == "__main__":
    main()
