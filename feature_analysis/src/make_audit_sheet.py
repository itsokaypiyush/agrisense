"""Build numbered contact sheets of segmentation overlays for the visual validation audit.

    python feature_analysis/src/make_audit_sheet.py --overlay-dir <overlays from run_extraction.py>

Samples N images per stage (seed 42), writes results/validation/audit_sheet_stage<k>.jpg and an
audit template CSV. Each image is rated by eye: good (head and parts correct), partial (head right,
part boundaries or a small leak wrong), fail (wrong object or large leak).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

MODULE = Path(__file__).resolve().parents[1]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--overlay-dir", required=True)
    ap.add_argument("--features", default=str(MODULE / "results/sunflower_features.csv"))
    ap.add_argument("--outdir", default=str(MODULE / "results/validation"))
    ap.add_argument("--per-stage", type=int, default=10)
    a = ap.parse_args(argv)

    df = pd.read_csv(a.features)
    sample = df.groupby("stage_id", group_keys=False).sample(n=a.per_stage, random_state=42)
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for sid, g in sample.groupby("stage_id"):
        tiles = []
        for k, r in enumerate(g.itertuples(), 1):
            im = cv2.imread(str(Path(a.overlay_dir) / Path(r.image_id).with_suffix(".jpg")))
            im = cv2.resize(im, (210, 280), interpolation=cv2.INTER_AREA)
            cv2.putText(im, str(k), (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            tiles.append(im)
            rows.append({"stage_id": sid, "sheet_index": k, "image_id": r.image_id, "rating": "", "note": ""})
        while len(tiles) % 5:
            tiles.append(np.zeros_like(tiles[0]))
        sheet = np.vstack([np.hstack(tiles[i:i + 5]) for i in range(0, len(tiles), 5)])
        cv2.imwrite(str(out / f"audit_sheet_stage{sid + 1}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    template = out / "visual_audit.csv"
    if not template.exists():
        pd.DataFrame(rows).to_csv(template, index=False)
    print(f"wrote {len(rows)} audit tiles to {out}")


if __name__ == "__main__":
    main()
