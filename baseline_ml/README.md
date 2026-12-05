# Kshitij's sunflower baseline module

Use Python 3.12 and install baseline_ml/requirements.txt from the repository root. Download the [original dataset, version 2](https://data.mendeley.com/datasets/byftmdzg4g/2), set SUNFLOWER_ZIP to its ZIP path and run notebooks 01 and 02 to prepare the images. Git LFS supplies the three trained model checkpoints.

Use shared/split_manifest_70_15_15.csv for the final 801 training, 173 validation and 171 test images. All paths in this paragraph are relative to baseline_ml. See [the benchmark report](docs/baseline_benchmark.md) for training and evaluation instructions and [the comparison handoff](docs/shared_test_handoff.md) for scoring another classifier.
