# 🌻 Sunflower Growth Stage Classifier

A deep learning pipeline that classifies sunflower images into **5 growth stages** using a pretrained `timm` backbone (ConvNeXt-Tiny, with EfficientNet-B2 as automatic fallback). The whole project runs as a **single Google Colab cell**: upload a dataset zip, and it extracts, splits, trains, evaluates, and summarises visual changes between stages.

## Growth Stages

| Label | Stage | Description |
|-------|-------|-------------|
| 0 | `Stage1_Young_Bud` | Small, closed bud |
| 1 | `Stage2_Mature_Bud` | Enlarged bud, not yet open |
| 2 | `Stage3_Early_Bloom` | Petals starting to open |
| 3 | `Stage4_Full_Bloom` | Fully open flower |
| 4 | `Stage5_Wilted` | Drying, browning, drooping head |

## Features

- **Interactive upload**: `google.colab.files.upload()` prompts for your `.zip`; it is extracted to `/content/dataset`.
- **Nested-folder detection**: finds the 5 class folders even if they sit inside sub-folders, and prints class counts.
- **Leak-free split**: stratified 80/20 train/val split on raw file paths *before* any augmentation.
- **Memory-safe loading**: JPEG draft mode and early downscaling prevent out-of-memory errors on high-resolution field photos.
- **Augmentations (train only)**: horizontal and vertical flips, rotation, colour jitter. Validation uses a deterministic resize + ImageNet normalisation.
- **Backbone**: `convnext_tiny` with ImageNet weights, falling back to `efficientnet_b2`.
- **Training**: AdamW, cosine annealing LR, label smoothing, class weights, and mixed precision (AMP) on CUDA.
- **Best checkpoint**: saved as `best_sunflower_cnn.pt`, selected by validation macro F1.
- **Evaluation**: loss/accuracy curves, classification report, confusion matrix.
- **Stage-to-stage analysis**: mean green / yellow / brown HSV percentages and foreground area ratio per stage, plus the percentage change between consecutive stages.
- **Robustness**: corrupt or truncated images are skipped, and `timm` is auto-installed if missing.

## Dataset Format

Zip file with one folder per class. Nesting is fine:

```
dataset.zip
└── (optional parent folder)/
    ├── Stage1_Young_Bud/
    ├── Stage2_Mature_Bud/
    ├── Stage3_Early_Bloom/
    ├── Stage4_Full_Bloom/
    └── Stage5_Wilted/
```

Folders are ordered by the number in their name (Stage1 to Stage5). Supported formats: `.jpg .jpeg .png .bmp .webp .tif .tiff`.

## Quick Start (Google Colab)

1. Open [Google Colab](https://colab.research.google.com/) and create a new notebook.
2. Select **Runtime → Change runtime type → GPU**.
3. Paste the contents of `sunflower_classifier.py` into a single cell.
4. Run the cell and upload your dataset `.zip` when prompted.
5. Wait for training to finish. Download `best_sunflower_cnn.pt` from the Colab file panel before the session ends.

## Configuration

Edit the `CONFIG` block at the top of the script:

| Parameter | Default | Notes |
|-----------|---------|-------|
| `IMG_SIZE` | `224` | Use `384` for finer detail (more GPU memory) |
| `BATCH_SIZE` | `32` | Lower to `16` on out-of-memory errors |
| `EPOCHS` | `15` | |
| `LR` | `3e-4` | |
| `WEIGHT_DECAY` | `1e-2` | |
| `LABEL_SMOOTHING` | `0.1` | |
| `VAL_FRACTION` | `0.20` | Stratified validation share |
| `BACKBONES` | `["convnext_tiny", "efficientnet_b2"]` | Tried in order |
| `FEATURE_IMGS_PER_CLASS` | `200` | Images per class for HSV stats (`None` = all) |

## Outputs

- `best_sunflower_cnn.pt`: checkpoint containing model weights, class names, backbone name, image size, and best validation metrics.
- Training/validation loss and accuracy curves.
- Classification report (precision, recall, F1 per stage).
- Confusion matrix on the validation set.
- Per-stage visual metrics table and stage-to-stage percentage change table.

## Stage-to-Stage Percentage Change

For each metric (green, yellow, brown, foreground %), the change from one stage to the next is:

```
change % = ((next_value - current_value) / current_value) * 100
```

> HSV thresholds are heuristic. Tune the ranges in `image_features()` to match your camera and lighting. "Foreground" is the union of the green, yellow and brown masks, not a learned segmentation.

## Results

| Metric | Value |
|--------|-------|
| Backbone | _fill in_ |
| Image size | _fill in_ |
| Val accuracy | _fill in_ |
| Val macro F1 | _fill in_ |

_Add your curves and confusion matrix screenshots here._

## Inference Example

```python
import torch, timm
from PIL import Image
from torchvision import transforms

ckpt = torch.load("best_sunflower_cnn.pt", map_location="cpu")
backbone = ckpt["backbone"].replace(" (scratch)", "")
model = timm.create_model(backbone, pretrained=False, num_classes=len(ckpt["class_names"]))
model.load_state_dict(ckpt["model_state"])
model.eval()

tf = transforms.Compose([
    transforms.Resize((ckpt["img_size"], ckpt["img_size"])),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])

img = tf(Image.open("sunflower.jpg").convert("RGB")).unsqueeze(0)
with torch.no_grad():
    pred = model(img).argmax(1).item()
print("Predicted stage:", ckpt["class_names"][pred])
```

## Requirements

- Python 3.9+
- `torch`, `torchvision`, `timm`, `scikit-learn`, `pandas`, `numpy`, `matplotlib`, `Pillow`

All are preinstalled on Colab except `timm`, which the script installs automatically.

## Troubleshooting

- **`AttributeError: module 'sympy' has no attribute 'logic'`**: Colab environment issue. Run `!pip install -q -U "sympy>=1.13.3" timm`, restart the runtime, then run the script in a fresh cell.
- **CUDA out of memory**: reduce `BATCH_SIZE` or `IMG_SIZE`.
- **Pretrained weights fail to download**: the script falls back to the next backbone, then to training from scratch (with a warning).

## Project Structure

```
.
├── sunflower_classifier.py   # single-cell Colab script
├── best_sunflower_cnn.pt     # generated after training
└── README.md
```

## License

Add your preferred license here (e.g. MIT).
