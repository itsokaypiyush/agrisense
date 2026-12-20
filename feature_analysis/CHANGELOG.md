# Changelog: feature_analysis

## 0.1.0 (2026-12-20)

- Classical fallback segmentation (GrabCut seeded at the image centre, with HSV rules for petals and disc) that writes the shared 0–3 mask.
- `extract_features(image, mask=None)` returns 21 shape, structure, colour, texture and composite features, with QA flags.
- Batch extraction over the shared 70/15/15 manifest, with an optional SegFormer mask directory.
- Stage statistics (the reference file for the digital twin), percentage changes under the team's pp and zero-baseline rules, Kruskal–Wallis and Holm-corrected Mann–Whitney tests with effect sizes, and plots.
- Visual segmentation audit (10 images per stage) and synthetic-image tests.
