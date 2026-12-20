# Prathamesh's feature analysis report

Module: `feature_analysis/` · Version 0.1.0 · 20 December 2026

This report covers feature selection, measurement method, validation, stage-wise statistics and percentage changes. The digital twin reads `results/stage_statistics.csv` as its reference. All numbers here come from the committed CSVs in `results/`.

## 1. Data

The analysis uses the 1,145 original images that Kshitij's 70/15/15 manifest (`baseline_ml/shared/split_manifest_70_15_15.csv`) places in train, validation or test. It skips the 110 rows that manifest marks as duplicates, and it never uses the supplied augmentations. The downloaded `Sunflower Stage Original.zip` matched the SHA-256 recorded in Kshitij's audit.

The statistics pool all three splits because they describe the population rather than train a model. `growth_analysis.py --splits train` rebuilds them from the training rows alone if the twin should never see test images. One image was excluded by the QA check (section 4.3), leaving 1,144.

| Stage | ID | Images used |
|---|---:|---:|
| Young Bud | 0 | 219 |
| Mature Bud | 1 | 253 |
| Early Bloom | 2 | 199 |
| Full Bloom | 3 | 189 |
| Wilted | 4 | 284 |

## 2. Observations that drove feature selection

A contact sheet of every stage showed the following:

- Young and Mature Buds are green heads among green leaves. Colour alone cannot separate the head from the plant.
- Yellow appears at the Mature Bud stage as petal tips emerge between the bracts. It dominates at Early Bloom and Full Bloom.
- The disc is green-yellow at Early Bloom and brown at Full Bloom. A wilted head is mostly brown or near-black, with grey, dried petals.
- Every photograph is centred on one head. Framing, distance and background vary, and there is no scale reference.
- Some Wilted images still look like full bloom, which suggests label noise. Kshitij's audit reports the same.

Two decisions follow. First, measurements must be relative to the frame or the head, because physical sizes are not recoverable. Second, the head has to be segmented before colour is measured, because whole-image colour would mostly describe the background.

## 3. Method

### 3.1 Segmentation (fallback until SegFormer masks arrive)

`segment_flower(image)` returns the shared mask: 0 background, 1 bud or head tissue, 2 petals, 3 disc.

1. The image is resized so its longest side is 320 pixels.
2. GrabCut is seeded on the assumption that the subject is centred. The central 12 % radius is set to definite foreground and the 60 % ellipse to probable foreground. Yellow connected to the centre is definite foreground. A 2 % frame band is definite background. GrabCut then runs for five iterations.
3. The connected component that best combines size and closeness to the centre is kept, and its holes are filled.
4. Petals are the head pixels that are yellow in HSV (OpenCV H 14–32, S ≥ 110, V ≥ 130). The disc is the non-petal area enclosed by the petal ring plus any brown or dark head tissue. A disc under 1 % of the head is discarded as noise.

### 3.2 Features

`extract_features(image, mask=None)` returns 21 features. Ratios lie between 0 and 1, and a value that cannot be measured is null. `results/feature_dictionary.csv` holds the full definitions.

| Group | Features |
|---|---|
| Shape | `head_area_ratio`, `head_diameter_ratio` (equivalent diameter divided by image diagonal), `circularity`, `aspect_ratio`, `solidity` |
| Structure | `petal_ratio`, `disc_ratio`, `disc_to_flower_ratio` |
| Colour (in the head) | `yellow_ratio`, `green_ratio`, `brown_ratio`, `mean_hue`, `mean_saturation`, `mean_value` |
| Texture (in the head) | `glcm_contrast`, `glcm_homogeneity`, `glcm_energy`, `glcm_correlation`, `grey_entropy` |
| Composite | `bloom_index` = (petals + disc) ÷ head; `wilting_index` = brown ÷ (yellow + brown) |

GLCM texture uses only pixels inside the head. Pairs that touch the background are dropped. The head crop is resized to 96 pixels on its longest side and lightly smoothed first (section 4.2 explains why).

### 3.3 Statistics

- For each stage and feature, the analysis reports the mean, standard deviation, median, quartiles, standard error and n.
- Changes follow the team rules. Percentage change is (next mean − current mean) ÷ current mean × 100. Ratio features are reported in percentage points (pp), with the relative change kept in `pct_change`. A zero baseline reports the absolute change.
- A Kruskal–Wallis test runs across all five stages, with ε² as the effect size.
- Each consecutive pair of stages gets a Mann–Whitney U test, Holm-corrected within each feature, with Cliff's δ as the effect size. Positive δ means the later stage tends to be larger.

## 4. Validation

### 4.1 Visual segmentation audit

Ten images per stage (seed 42) were drawn and their overlays rated by eye. The sheets are `results/validation/audit_sheet_stage*.jpg` and the ratings are in `visual_audit.csv`. A good rating means the head and its parts are correct. Partial means the head is right but a part boundary is wrong or there is a small leak. Fail means the wrong object or a large leak.

| Stage | Good | Partial | Fail |
|---|---:|---:|---:|
| Young Bud | 5 | 3 | 2 |
| Mature Bud | 4 | 5 | 1 |
| Early Bloom | 5 | 4 | 1 |
| Full Bloom | 8 | 2 | 0 |
| Wilted | 7 | 3 | 0 |
| Total | 29 | 17 | 4 |

46 of 50 heads are usable, and 29 of 50 are fully correct. There are two systematic errors:
- Buds leak into adjacent leaves and stems, because they are green on green. This inflates the shape features for stages 1 and 2.
- At Early Bloom the green-yellow disc is often labelled as petals, so `disc_ratio` is under-measured for that stage. This explains the small Mature Bud → Early Bloom dip.

Both errors are exactly what Piyush's SegFormer masks should fix in week 8. Rerun with `--mask-dir` and compare.

### 4.2 Measurement stability

`validate_stability.py` runs the full pipeline again on horizontally flipped and 75 %-downscaled copies of the 50 audit images. It reports the median absolute change divided by the spread of the five stage means. Values well below 1 mean the perturbation matters much less than growth.

| Features | Flip | Downscale 0.75 |
|---|---:|---:|
| Colour ratios, petal, disc and bloom ratios, head size, mean HSV | ≤ 0.02 | ≤ 0.02 |
| GLCM energy and homogeneity | 0.04–0.06 | 0.04–0.06 |
| GLCM contrast and correlation, grey entropy | 0.03–0.19 | 0.11–0.14 |
| Circularity, solidity | 0.05–0.08 | 0.23–0.25 |

The first version computed GLCM at the photo's resolution. There, downscaling moved contrast by 0.85 and correlation by 1.26 times the stage spread, so the texture was mostly measuring resampling. Normalising the head crop to a fixed size reduced this to 0.14 and 0.11. Circularity and solidity remain sensitive because petal outlines are jagged and the perimeter depends on segmentation detail.

### 4.3 QA flags and tests

- Images are flagged `tiny_head` when the head covers less than 1 % of the frame, and `border_leak` when it covers more than half of a ring 4 % inside the frame edge. Only one image was flagged, a frame-filling full-bloom close-up. Leaf leaks rarely reach the frame edge, so the audit (4.1) is the real quality measure.
- `tests/test_features.py` covers a synthetic flower of known geometry (area within 3 %, disc ratio within 5 %, segmentation IoU above 0.9), flip invariance, mask validation, null handling and the percentage-change rules. All 8 tests pass.

## 5. Results

### 5.1 Stage means (± standard deviation)

| Feature | Young Bud | Mature Bud | Early Bloom | Full Bloom | Wilted |
|---|---|---|---|---|---|
| green_ratio | 0.774 ± 0.142 | 0.369 ± 0.213 | 0.087 ± 0.066 | 0.002 ± 0.004 | 0.013 ± 0.022 |
| yellow_ratio | 0.014 ± 0.025 | 0.234 ± 0.143 | 0.721 ± 0.104 | 0.829 ± 0.087 | 0.287 ± 0.320 |
| brown_ratio | 0.018 ± 0.039 | 0.119 ± 0.101 | 0.070 ± 0.062 | 0.155 ± 0.086 | 0.544 ± 0.249 |
| petal_ratio | 0.010 ± 0.023 | 0.196 ± 0.134 | 0.707 ± 0.113 | 0.793 ± 0.088 | 0.270 ± 0.311 |
| disc_ratio | 0.008 ± 0.032 | 0.051 ± 0.076 | 0.034 ± 0.045 | 0.144 ± 0.088 | 0.445 ± 0.243 |
| bloom_index | 0.019 ± 0.047 | 0.247 ± 0.155 | 0.741 ± 0.099 | 0.937 ± 0.045 | 0.716 ± 0.235 |
| wilting_index | 0.533 ± 0.268 | 0.321 ± 0.175 | 0.089 ± 0.079 | 0.158 ± 0.086 | 0.690 ± 0.327 |
| head_area_ratio | 0.132 ± 0.067 | 0.213 ± 0.086 | 0.273 ± 0.121 | 0.461 ± 0.133 | 0.289 ± 0.197 |
| head_diameter_ratio | 0.269 ± 0.074 | 0.353 ± 0.078 | 0.399 ± 0.090 | 0.525 ± 0.077 | 0.396 ± 0.140 |
| aspect_ratio | 0.687 ± 0.159 | 0.775 ± 0.138 | 0.796 ± 0.093 | 0.884 ± 0.075 | 0.818 ± 0.124 |
| mean_saturation | 0.672 ± 0.105 | 0.671 ± 0.134 | 0.813 ± 0.061 | 0.914 ± 0.050 | 0.486 ± 0.270 |
| mean_value | 0.591 ± 0.073 | 0.600 ± 0.082 | 0.745 ± 0.080 | 0.728 ± 0.084 | 0.472 ± 0.185 |

`stage_statistics.csv` holds all 21 features. The plots are `colour_trends.png` and `feature_boxplots.png` in `results/plots/`.

### 5.2 Changes between consecutive stages

The unit is pp for ratio features and % for everything else. `percentage_change_heatmap.png` shows all 21 features.

| Feature | Young → Mature Bud | Mature Bud → Early Bloom | Early → Full Bloom | Full Bloom → Wilted |
|---|---:|---:|---:|---:|
| green_ratio | −40.5 pp | −28.2 pp | −8.6 pp | +1.2 pp |
| yellow_ratio | +22.0 pp | +48.7 pp | +10.7 pp | −54.1 pp |
| brown_ratio | +10.1 pp | −4.9 pp | +8.6 pp | +38.8 pp |
| petal_ratio | +18.6 pp | +51.1 pp | +8.6 pp | −52.2 pp |
| disc_ratio | +4.3 pp | −1.7 pp | +11.0 pp | +30.1 pp |
| bloom_index | +22.9 pp | +49.4 pp | +19.6 pp | −22.1 pp |
| wilting_index | −21.1 pp | −23.3 pp | +6.9 pp | +53.2 pp |
| head_area_ratio | +8.2 pp | +6.0 pp | +18.8 pp | −17.2 pp |
| head_diameter_ratio | +31.1 % | +13.0 % | +31.7 % | −24.5 % |
| mean_saturation | −0.1 % | +21.2 % | +12.3 % | −46.8 % |
| mean_hue | −14.0 % | −20.6 % | −20.1 % | +126.3 % |

### 5.3 Which features separate the stages

Ranked by Kruskal–Wallis ε² (all p < 0.001):
- Strong (ε² > 0.6): `green_ratio` 0.85, `bloom_index` 0.80, `petal_ratio` 0.72, `yellow_ratio` 0.72, `brown_ratio` 0.69, `disc_ratio` 0.67
- Moderate (0.3–0.6): `wilting_index`, `mean_saturation`, `mean_hue`, `disc_to_flower_ratio`, `mean_value`, `head_diameter_ratio`, `head_area_ratio`, `glcm_energy`, `glcm_homogeneity`, `grey_entropy`
- Weak (< 0.25): `circularity`, `glcm_correlation`, `aspect_ratio`, `glcm_contrast`, `solidity`

The consecutive tests (`statistical_tests.csv`) show which features mark each transition:
- Young Bud → Mature Bud: green falls and yellow appears (Cliff's δ −0.85 and +0.90).
- Mature Bud → Early Bloom: the petals open (petal_ratio δ +0.98, yellow +0.98).
- Early Bloom → Full Bloom: hue (δ −0.99), green (−0.95) and the bloom index (+0.96) separate the stages best.
- Full Bloom → Wilted: yellow and petals collapse (δ −0.90 and −0.89), saturation drops (−0.93), and brown and the wilting index rise (+0.87 and +0.88).

### 5.4 Recommended core feature set for the twin

`green_ratio`, `yellow_ratio`, `brown_ratio`, `petal_ratio`, `disc_ratio`, `bloom_index`, `wilting_index`, `mean_saturation` and `head_diameter_ratio` combine large stage effects with stable measurement. Texture features should be supporting evidence only. Circularity and solidity have small effects and are sensitive to segmentation, so they should not drive the twin's state.

## 6. Interpretation and limitations

- **Population, not plants.** The dataset does not follow individual plants, so these changes are differences between stage populations. They are not the growth trajectory of one plant.
- **Framing confounds size.** The 17 pp drop in `head_area_ratio` from Full Bloom to Wilted probably reflects how wilted heads were photographed (from further away, drooping), not shrinkage. Size features are relative to the frame and should not be read as growth rates.
- **Small denominators.** `wilting_index` is high for Young Buds (0.53) only because buds have almost no yellow or brown, so the ratio rests on a few pixels. It is meaningful from Mature Bud onwards.
- **Fallback segmentation errors** (section 4.1) bias bud shape features and the Early Bloom disc. Per-stage means are robust to the occasional failure but not to the systematic ones.
- **Label noise.** Some Wilted images look like full bloom, which pulls the Wilted means towards Full Bloom and widens its spread.
- **Colour thresholds** were tuned by eye on this dataset's daylight photos. They may need retuning for other cameras or lighting.

## 7. Integration (week 8)

- **Piyush:** export SegFormer masks as single-channel PNGs (labels 0–3) at `<dir>/<image_id>.png`. Then run `run_extraction.py --mask-dir <dir>` and `growth_analysis.py`. The `segmentation_source` column confirms which images used a mask. Compare the result with this fallback baseline.
- **Azlaan:** call `extract_features(rgb_image, mask)` for an uploaded image. Compare the result with `stage_statistics.csv`, keyed by `stage_id` and `feature`, using `mean`, `std`, `q1`, `q3` and `n`. Treat `None` as missing, never as 0.
