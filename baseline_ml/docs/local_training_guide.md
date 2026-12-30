# Running Kshitij's sunflower models on this computer

The project is saved in Documents under ChatGPT, in the folder named TWIN SUNFLOWER LY PROJECT. Open PowerShell in that folder for the commands below. The original ZIP is in Downloads. The 1,145 selected images are already extracted in baseline_ml/data/raw.

## Open the notebooks

```powershell
.\.venv\Scripts\jupyter-lab.exe baseline_ml\notebooks
```

Notebooks 01 and 02 audit the ZIP and prepare the images. Notebooks 03 through 05 train the custom CNN, ResNet50 and EfficientNetV2-S. Notebook 06 compares their saved checkpoints. To review results immediately, open [the benchmark report](baseline_benchmark.md) or [the confusion matrices](../results/plots/confusion_matrices.png).

## How the training worked

The target was a five-way choice among Young Bud, Mature Bud, Early Bloom, Full Bloom and Wilted. After excluding supplied augmentations and exact repeats, groups of similar original photographs were assigned together. The final manifest contains 801 training, 173 validation and 171 test images. Training images updated the model weights. Validation images determined which epoch to save. The test set measured the selected model's performance.

Every input was oriented using its image metadata, converted to RGB, resized and normalized with ImageNet channel means and standard deviations. The custom CNN learned its own image features from 80 × 80 inputs. Its three convolutional blocks used 16, 32 and 64 channels. Training ran for 16 epochs with a 50% chance to flip each training batch horizontally.

The two transfer models used 160 × 160 inputs. ResNet50 and EfficientNetV2-S first computed features with their ImageNet-trained weights held fixed. Each learned a new linear layer that maps those features to five stage scores. Training ran for 40 epochs per classifier head. All three models used PyTorch on CPU, shuffled batches of 32, AdamW with learning rate 0.001, cross-entropy loss and seed 42.

After each epoch, each stage received equal weight in the validation macro F1 score. The first checkpoint with the highest score was kept. Selected epochs were 10 for the custom CNN, 19 for ResNet50 and 22 for EfficientNetV2-S. The saved checkpoints include the class order, input size, epoch, weights and fingerprint of the final split.

## Run from PowerShell

To evaluate the existing weights on the held-out images and regenerate the metrics:

```powershell
.\.venv\Scripts\python.exe baseline_ml\src\baselines.py evaluate
```

To repeat training, run the following commands from a separate copy of the project if you want to retain the original checkpoints and metrics. Training writes to baseline_ml/models and baseline_ml/results/metrics. First-time transfer training needs the pretrained weights in the PyTorch cache or internet access.

```powershell
.\.venv\Scripts\python.exe baseline_ml\src\baselines.py train
.\.venv\Scripts\python.exe baseline_ml\src\baselines.py evaluate
.\.venv\Scripts\python.exe baseline_ml\src\figures.py
```

To rebuild the environment on Windows with Python 3.12:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r baseline_ml\requirements.txt
```
