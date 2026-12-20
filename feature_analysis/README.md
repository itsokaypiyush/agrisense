# Prathamesh's feature analysis module

Morphological, colour and texture features for the sunflower growth stages, their stage-wise statistics and percentage changes. The digital twin reads this module's reference statistics. The full methodology and results are in [the feature analysis report](docs/feature_analysis_report.md).

## Layout

| Path | Contents |
|---|---|
| `src/segmentation.py` | Classical fallback segmentation: `segment_flower(image)` returns the shared 0–3 mask |
| `src/features.py` | `extract_features(image, mask=None)`: the shared interface |
| `src/run_extraction.py` | Runs extraction over the split manifest and writes `results/sunflower_features.csv` |
| `src/growth_analysis.py` | Writes stage statistics, percentage changes, significance tests and plots |
| `src/make_audit_sheet.py` | Builds the overlay sheets for the visual segmentation audit |
| `src/validate_stability.py` | Checks how much each feature moves under flipping and downscaling |
| `tests/` | Synthetic-image and contract tests (`pytest feature_analysis/tests`) |
| `results/` | CSV outputs, `plots/`, `validation/` |

## Interfaces

`extract_features(image, mask=None)`
- `image` is an RGB `uint8` array of shape (H, W, 3).
- `mask` is optional. It must be an integer array of the same H and W, labelled 0 background, 1 bud/head tissue, 2 petals and 3 disc. This is the output of Piyush's `segment_flower`. Without a mask, the classical fallback is used.
- The function returns a dict of 21 named features. Ratios lie between 0 and 1. A value that cannot be measured is `None`.
- `with_qa=True` adds the `segmentation_source`, `border_contact` and `qa_flag` columns.

`results/stage_statistics.csv` holds the reference statistics. It is keyed by `stage_id` (0–4, matching `baseline_ml/shared/class_mapping.json`) and `feature`, with `mean`, `std`, `median`, `q1`, `q3`, `sem`, `n` and `n_missing`. `results/feature_dictionary.csv` describes every feature.

## Reproduce

Use Python 3.12 and run every command from the repository root.

```bash
python -m venv .venv && .venv/bin/pip install -r feature_analysis/requirements.txt
# The original images: "Sunflower Stage Original.zip" from https://data.mendeley.com/datasets/byftmdzg4g/2
# (SHA-256 17a01737…2f32), extracted so that <DATA>/Sunflower Stage Original/Stage1 (Young_Bud)/… exists
python feature_analysis/src/run_extraction.py --data-root <DATA> --overlay-dir <OVERLAYS>
python feature_analysis/src/growth_analysis.py
python feature_analysis/src/make_audit_sheet.py --overlay-dir <OVERLAYS>
python feature_analysis/src/validate_stability.py --data-root <DATA>
pytest feature_analysis/tests
```

`run_extraction.py` reads Kshitij's `baseline_ml/shared/split_manifest_70_15_15.csv`. Until that branch is merged, pass `--manifest` with a copy of the file, for example from `git show origin/kshitij/baseline-ml:baseline_ml/shared/split_manifest_70_15_15.csv`. Rows the manifest marks as duplicates are skipped.

To use SegFormer masks, write them as single-channel PNGs at `<MASKS>/<image_id with .png>`. Then add `--mask-dir <MASKS>` to the extraction command and rerun the analysis. The `segmentation_source` column shows which images used a supplied mask.

This module was built with help from Claude Code.
