<div align="center">

# Catching a CNN That Cheats: Shortcut Learning in Image Classification

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.16.0-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![torchvision](https://img.shields.io/badge/torchvision-0.29.2-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-3.11.2-11557C?style=for-the-badge)
![Fashion-MNIST](https://img.shields.io/badge/Dataset-Fashion--MNIST-4B0082?style=for-the-badge)

**Author:** VISSHAL BALAJI &nbsp;|&nbsp; **Registration Number:** 25BCE2502

</div>

---

## Overview

Convolutional Neural Networks (CNNs) can achieve high validation accuracy while failing to learn the underlying visual concepts of a task—a phenomenon known as **shortcut learning** (or *Clever Hans* behavior). When a spurious correlation exists in the training distribution, a model will often exploit the simplest predictive signal rather than learning generalizable object features.

This project demonstrates shortcut learning and its mitigation on a binary classification task (**T-shirt** vs. **Shirt**) from the **Fashion-MNIST** dataset, and uses **patch-based occlusion sensitivity** to expose what each model actually relies on at inference time.

---

## Experimental Setup

Two identical 2-layer CNNs are trained for 5 epochs with Adam (`lr=1e-3`) on Fashion-MNIST classes `0` (T-shirt) and `6` (Shirt):

| Model | Training Intervention |
|---|---|
| **Biased** | A `4x4` white square is placed in the top-left corner (`[1:5, 1:5]`) of **every Shirt** image and **no T-shirt** images, creating a 100% spurious correlation. |
| **Fixed** | The same `4x4` white square is applied to a **random 50% of all training images** across both classes, making the artifact uninformative for classification. |

Both models are then evaluated under three test conditions:
1. **No square** — clean test images without any artifact.
2. **Square on shirts** — test images matching the biased training distribution.
3. **Square on T-shirts** — adversarial distribution shift where the spurious cue is placed on the opposite class.

---

## Results

| Test Set | Biased Model | Fixed Model |
|---|---:|---:|
| **No square** | 50.0% | 86.2% |
| **Square on shirts** | 100.0% | 85.7% |
| **Square on T-shirts** | 0.0% | 86.8% |

![Test Accuracy Comparison](assets/results.png)

### Occlusion Sensitivity Heatmaps

To inspect spatial reliance, each `4x4` patch is systematically blacked out on four test Shirt images containing the white square, measuring the drop in predicted probability for the **Shirt** class (red indicates a confidence drop when that patch is occluded).

![Occlusion Sensitivity Heatmaps](assets/heatmaps.png)

---

## Key Observations

- **Complete shortcut reliance in the Biased model:** Despite achieving **100.0%** accuracy when the square appears on shirts, the Biased model drops to **50.0%** (random chance) when the square is removed and collapses to **0.0%** when the square is placed on T-shirts.
- **Spatial attribution confirms the cheat:** The Biased model's occlusion heatmaps show strong red sensitivity isolated exclusively to the top-left `4x4` square, with virtually zero attribution on the garment itself.
- **Decorrelating the cue restores generalization:** Randomizing the square across both classes forces the Fixed model to ignore the artifact, maintaining consistent accuracy (**85.7%–86.8%**) across all three test sets while shifting occlusion sensitivity onto actual clothing features.

---

## Limitations

- The planted `4x4` white square is an artificially obvious spurious feature compared to subtle shortcuts found in real-world datasets (e.g., background textures, lighting, or watermarks).
- The experiment evaluates a single binary class pair from Fashion-MNIST using one random seed (`seed=0` for training, `seed=1` for data/model setup).

---

## Project Structure

```text
cnn-shortcut-learning/
├── assets/
│   ├── results.png      # Test accuracy comparison plot
│   └── heatmaps.png     # Occlusion sensitivity visualization
├── shortcut.py          # Training, evaluation, accuracy chart, and occlusion heatmaps
├── requirements.txt     # Python dependencies
├── .gitignore           # Excludes data/, .venv/, and __pycache__/
└── README.md
```

---

## Getting Started

### Run Locally

```bash
git clone https://github.com/visshalb2007/cnn-shortcut-learning.git
cd cnn-shortcut-learning

python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
python shortcut.py
```

Running `shortcut.py` downloads Fashion-MNIST into `data/`, trains both models, prints the test accuracies, and generates `assets/results.png` and `assets/heatmaps.png`.

### Run in Google Colab

Paste the contents of `shortcut.py` into a Google Colab cell and run it directly.
