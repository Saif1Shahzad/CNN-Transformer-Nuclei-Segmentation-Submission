# CNN–Transformer Nuclei Segmentation in Digital Pathology

> A hybrid **CellViT** implementation combining Vision Transformers and CNN decoders for nuclei instance segmentation and classification on the **PanNuke** dataset.

---

## 📑 Table of Contents

1. [Overview](#1-overview)
2. [Project Phases](#2-project-phases)
3. [Repository Structure](#3-repository-structure)
4. [Installation & Environment Setup](#4-installation--environment-setup)
5. [Data Preparation](#5-data-preparation)
6. [Downloading Checkpoints](#6-downloading-checkpoints)
7. [Training (`train.py`)](#7-training-trainpy)
8. [Inference (`inference.py`)](#8-inference-inferencepy)
9. [Inference Demo Notebook](#9-inference-demo-notebook)
10. [Configuration (`config.yaml`)](#10-configuration-configyaml)
11. [Evaluation Metrics](#11-evaluation-metrics)
12. [Results](#12-results)
13. [Authors & Acknowledgments](#13-authors--acknowledgments)
14. [License](#14-license)

---

## 1. Overview

This project explores supervised deep learning for **nuclei instance segmentation and classification** in histopathology images. It implements a hybrid **CNN–Transformer** architecture (CellViT) that pairs a Vision Transformer encoder with multi-task CNN decoder heads for:

- **Binary segmentation** — foreground nuclei vs. background
- **HoVer maps** — horizontal and vertical distance maps for instance separation
- **Classification** — 5 nucleus types (Neoplastic, Inflammatory, Connective, Dead, Epithelial)

The model is trained and evaluated on the [PanNuke](https://warwick.ac.uk/fac/cross_fac/tia/data/pannuke) dataset using 3-fold cross-validation.

---

## 2. Project Phases

| Phase | Description | Key Result |
|---|---|---|
| **Assignment 1** | Literature review and hybrid CNN–Transformer proposal | — |
| **Assignment 2 (Constrained)** | Frozen ViT-256 encoder, 10 epochs, batch 8 | mPQ = **7.32%** |
| **Assignment 2 (Improved)** | Fine-tuned encoder, class-weighted CE, AMP, 30 epochs | mPQ = **14.22%** (+94%) |
| **Assignment 3** | Cross-domain eval on MoNuSeg; CART architecture proposal | Binary Dice = **83.24%** |

---

## 3. Repository Structure

```text
CNN-Transformer-Nuclei-Segmentation-Submission/
├── checkpoints/                    # Model weights (.pth)
│   └── checkpoints_info.md         # Download link for weights (Google Drive)
├── data/
│   └── pannuke/                    # PanNuke dataset (3-fold split)
│       ├── fold1/
│       │   ├── images/             # train_image_000.npy, test_image_000.npy ...
│       │   └── masks/              # train_mask_000.npy,  test_mask_000.npy  ...
│       ├── fold2/
│       └── fold3/
├── notebooks/
│   └── 01_inference_demo.ipynb     # Interactive inference demo
├── results/
│   ├── baseline_metrics.json       # Constrained track metrics
│   ├── improved_metrics.json       # Improved track metrics
│   └── training_log.csv            # Epoch-by-epoch training log
├── src/                            # Core source modules
│   ├── __init__.py
│   ├── dataset.py                  # PanNukeDataset class
│   ├── model.py                    # CellViT model definition
│   └── utils.py                    # Utility functions
├── config.yaml                     # Central training configuration
├── inference.py                    # Standalone inference script
├── train.py                        # Standalone training script
├── requirements.txt                # Python dependencies
└── README.md                       # This file
```

---

## 4. Installation & Environment Setup

**Requires:** Python 3.8+, CUDA 11.8+ (for GPU training)

### Step 1 — Create a virtual environment

```bash
# Using venv
python -m venv venv
source venv/bin/activate          # Linux / macOS
venv\Scripts\activate             # Windows

# Or using conda
conda create -n cellvit python=3.9 -y
conda activate cellvit
```

### Step 2 — Install PyTorch with CUDA

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### Step 3 — Install remaining dependencies

```bash
pip install -r requirements.txt
```

---

## 5. Data Preparation

The training and inference scripts expect the PanNuke dataset in the following layout inside `data/pannuke/`:

```text
data/pannuke/
├── fold1/
│   ├── images/
│   │   ├── train_image_000.npy    # (256, 256, 3) uint8
│   │   ├── train_image_001.npy
│   │   └── test_image_000.npy
│   └── masks/
│       ├── train_mask_000.npy     # (256, 256, 6) — 5 cell-type channels + background
│       └── test_mask_000.npy
├── fold2/
└── fold3/
```

Each image `.npy` file is a `(256, 256, 3)` uint8 array. Each mask `.npy` file is a `(256, 256, 6)` array where channels 0–4 correspond to the 5 nucleus classes and channel 5 is background.

---

## 6. Downloading Checkpoints

Pre-trained weights are **not bundled in this repository** due to file size. Download them from Google Drive:

📥 **[Download Checkpoints ZIP](https://drive.google.com/file/d/1kj91BLMVXK5I10vLOJWxtA53b4QIMsU7/view?usp=drive_link)**

After downloading:

1. Unzip the archive.
2. Place the extracted `.pth` files into the `checkpoints/` directory:

```text
checkpoints/
├── assignment2_improved_best_model_fold1.pth
├── assignment2_improved_best_model_fold2.pth
└── assignment2_improved_best_model_fold3.pth
```

---

## 7. Training (`train.py`)

All scripts must be run from the **repository root directory**.

### Quick start — single fold

```bash
python train.py --fold 1
```

### Full improved-track run (fine-tuned encoder, 30 epochs)

```bash
python train.py \
    --config config.yaml \
    --fold 1 \
    --epochs 30 \
    --batch_size 8 \
    --lr 0.0002
```

### Constrained-track run (frozen encoder)

```bash
python train.py \
    --config config.yaml \
    --fold 1 \
    --epochs 10 \
    --batch_size 8 \
    --freeze_encoder
```

### Train all 3 folds sequentially (full cross-validation)

```bash
python train.py --all_folds
```

### Full argument reference

| Argument | Type | Default | Description |
|---|---|---|---|
| `--config` | `str` | `config.yaml` | Path to the YAML configuration file |
| `--fold` | `int` | `1` | Test fold ID — `1`, `2`, or `3`. The other two folds are used for training + validation |
| `--epochs` | `int` | `None` | Override number of training epochs (falls back to `config.yaml`) |
| `--batch_size` | `int` | `None` | Override batch size (falls back to `config.yaml`) |
| `--lr` | `float` | `None` | Override learning rate (falls back to `config.yaml`) |
| `--seed` | `int` | `None` | Override random seed for reproducibility |
| `--freeze_encoder` | flag | `False` | Freeze the ViT encoder weights (constrained track) |
| `--amp` | flag | `True` | Use Automatic Mixed Precision (AMP) training |
| `--all_folds` | flag | `False` | Train folds 1, 2, and 3 sequentially and print CV summary |
| `--save_config` | flag | `False` | Save the final merged config to `outputs/config_merged.yaml` |

### Outputs

After training, the following are saved to `outputs/` and `checkpoints/`:

```text
checkpoints/
└── assignment2_improved_best_model_fold<N>.pth   # Best val-loss checkpoint

outputs/
├── fold<N>_history.json                          # Per-epoch loss & metric history
├── fold<N>_results.json                          # Final test-set metrics
└── cv_summary.json                               # Mean ± std across folds (--all_folds only)

logs/                                             # Training logs
```

---

## 8. Inference (`inference.py`)

### Quick start

```bash
python inference.py \
    --checkpoint checkpoints/assignment2_improved_best_model_fold1.pth \
    --data_dir data/pannuke \
    --fold 1 \
    --split test
```

### Visualize predictions (4 samples saved to file)

```bash
python inference.py \
    --checkpoint checkpoints/assignment2_improved_best_model_fold1.pth \
    --data_dir data/pannuke \
    --fold 1 \
    --split test \
    --output_dir outputs/inference \
    --n_vis 4
```

### Full argument reference

| Argument | Type | Default | Description |
|---|---|---|---|
| `--checkpoint` | `str` | `None` | Path to `.pth` checkpoint. If omitted, random weights are used |
| `--data_dir` | `str` | `pannuke` | Root directory containing `fold1/`, `fold2/`, `fold3/` |
| `--fold` | `int` | `1` | Fold to load data from — `1`, `2`, or `3` |
| `--split` | `str` | `test` | Data split: `train`, `val`, or `test` |
| `--output_dir` | `str` | `outputs/inference` | Directory to save metrics JSON and visualizations |
| `--n_vis` | `int` | `4` | Number of sample images to visualize and save |
| `--encoder` | `str` | `vit_base_patch16_224` | timm encoder name (must match the checkpoint) |
| `--no_stain_norm` | flag | `False` | Disable Macenko H&E stain normalization |
| `--seg_threshold` | `float` | `0.5` | Foreground probability threshold for binary segmentation |
| `--small_obj_threshold` | `int` | `10` | Minimum nucleus area in pixels (smaller instances removed) |
| `--device` | `str` | `None` | Device: `cuda`, `cpu`, or `None` (auto-detect) |

### Outputs

```text
outputs/inference/
├── metrics_fold<N>_<split>.json          # mPQ, F1_detection, per-class PQ
└── predictions_fold<N>_<split>.png       # Visualization: original | GT | pred | instances
```

### Python API usage

```python
from inference import CellViTInference

runner = CellViTInference(
    checkpoint_path="checkpoints/assignment2_improved_best_model_fold1.pth",
    stain_norm=True,
    device="cuda",
)

# Run on a list of (256, 256, 3) uint8 numpy arrays
results = runner.run(images)

# Each result dict contains:
#   'instance_map'  : (H, W) int32  — unique ID per nucleus
#   'class_map'     : (H, W) int64  — class label (1–5) per nucleus pixel
#   'num_nuclei'    : int

# Visualize
runner.visualize(images, results, gt_masks=masks, n_samples=4,
                 save_path="outputs/my_predictions.png")

# Evaluate against ground-truth masks (N, H, W, 6)
metrics = runner.evaluate(images, masks)
print(metrics["mPQ"], metrics["F1_detection"])
```

---

## 9. Inference Demo Notebook

An interactive end-to-end inference walkthrough is provided in:

```
notebooks/01_inference_demo.ipynb
```

Open it with Jupyter and run all cells. It will:
1. Load a pre-trained checkpoint from `checkpoints/`
2. Run inference on test images from `data/pannuke/`
3. Display side-by-side GT vs. prediction overlays
4. Print mPQ and F1-Detection scores

---

## 10. Configuration (`config.yaml`)

`config.yaml` is the single source of truth for all training hyperparameters. CLI arguments override any value in the YAML. Key sections:

| Section | Key parameters |
|---|---|
| `paths` | `data_dir`, `output_dir`, `checkpoint_dir`, `log_dir` |
| `data` | `patch_size` (224), `num_folds` (3), `val_ratio` (0.15), augmentation, stain normalization |
| `model` | `encoder.name` (`vit_base_patch16_224`), `encoder.freeze`, decoder channels |
| `training` | `batch_size` (8), `num_epochs` (30), `learning_rate` (2e-4), `mixed_precision`, early stopping |
| `loss` | `lambda_seg`, `lambda_hover`, `lambda_cls` — loss weights for each head |
| `evaluation` | `seg_threshold` (0.5), `iou_threshold` (0.5), `small_object_threshold` (10) |
| `device` | `type` (`cuda`/`cpu`), `gradient_checkpointing` |

To reproduce the **improved track** run exactly:

```bash
python train.py --config config.yaml --fold 1 --save_config
```

---

## 11. Evaluation Metrics

### Panoptic Quality (PQ)

$$PQ = \frac{\sum_{(p,g) \in TP} \text{IoU}(p,g)}{|TP| + \frac{1}{2}|FP| + \frac{1}{2}|FN|}$$

PQ = **SQ** (Segmentation Quality — avg IoU of matched pairs) × **DQ** (Detection Quality — F1 of matched instances). An instance pair is a TP if IoU ≥ 0.5.

**Mean PQ (mPQ)** averages PQ across the 5 nucleus classes.

### Dice Coefficient (binary)

$$\text{Dice} = \frac{2|P \cap G|}{|P| + |G|}$$

Used for pixel-level foreground overlap on the MoNuSeg cross-domain evaluation.

### F1-Detection

Class-agnostic detection F1: an instance is a true positive if it is matched to a ground-truth nucleus with IoU ≥ 0.5.

---

## 12. Results

| Track | Epochs | Encoder | mPQ | F1-Detection |
|---|---|---|---|---|
| Constrained | 10 | Frozen ViT-256 | 7.32% | — |
| Improved | 30 | Fine-tuned ViT-256 | **14.22%** | — |
| Cross-domain (MoNuSeg) | — | Fine-tuned ViT-256 | — | Binary Dice **83.24%** |

Detailed per-class results are available in `results/improved_metrics.json`.

---

## 13. Authors & Acknowledgments

### Team

| Name | Student ID |
|---|---|
| Muhammad Noor | i23-2515 |
| Shahoud Shahid | i23-2520 |
| Saif Shehzad | i23-2634 |

### Instructors

- **Dr. Qurat Ul Ain**
- **Dr. Zohair Ahmed**
- **Mr. Ubaid Ur Rehman**

Special thanks to the authors of **CellViT** and the **PanNuke** consortium for their open-access datasets and codebases.

---

## 14. License

This project is licensed under the **MIT License**.

Copyright (c) 2026 Muhammad Noor, Shahoud Shahid, Saif Shehzad

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
