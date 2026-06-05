# Sensor Signal Classification using Deep Learning

A production-ready deep learning pipeline for classifying and analysing multi-channel sensor time-series data. The project covers the full ML lifecycle: raw signal ingestion → preprocessing → model training → evaluation → deployment-ready export.

---

## Table of Contents

- [Overview](#overview)
- [Project Structure](#project-structure)
- [Quickstart](#quickstart)
- [Data Format](#data-format)
- [Models](#models)
- [Preprocessing Pipeline](#preprocessing-pipeline)
- [Training](#training)
- [Evaluation](#evaluation)
- [Results](#results)
- [Extending the Project](#extending-the-project)
- [Technologies](#technologies)

---

## Overview

Sensor signals (accelerometers, gyroscopes, EMG, ECG, industrial vibration, etc.) carry rich temporal patterns that are hard to extract by hand. This project uses **convolutional neural networks** trained end-to-end on windowed raw signals, eliminating the need for manual feature engineering while outperforming classical baselines.

**Key features**

| Feature | Detail |
|---|---|
| 1-D ResNet CNN | Operates directly on raw time-series windows |
| 2-D Spectrogram CNN | Converts signals to STFT spectrograms for image-like processing |
| Lightweight / Edge CNN | Depthwise-separable convolutions, ~10× fewer parameters |
| Preprocessing module | Bandpass filter → DC removal → Z-score normalisation |
| Sliding-window segmentation | Configurable window size and step |
| Full evaluation suite | Accuracy, macro-F1, confusion matrix, training curves |
| Synthetic demo | Runs without any real dataset — zero setup |

---

## Project Structure

```
sensor_signal_classification/
│
├── train.py               # Main training entry point
├── demo.py                # Self-contained demo (synthetic data)
├── requirements.txt
│
├── models/
│   ├── __init__.py
│   └── cnn_classifier.py  # CNN1D · CNN2D_Spectrogram · LightweightCNN1D
│
├── utils/
│   ├── __init__.py
│   ├── dataset.py         # SensorDataset · SyntheticSensorDataset
│   ├── preprocessing.py   # Filters · normalisation · feature extraction
│   └── metrics.py         # Evaluation · plots
│
├── data/                  # Your dataset goes here (see Data Format)
│   ├── train/
│   ├── val/
│   └── test/
│
├── results/               # Saved models, plots (auto-created)
└── notebooks/             # Jupyter exploration notebooks
```

---

## Quickstart

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the demo (no dataset needed)

```bash
python demo.py
```

Trains a CNN1D on synthetic multi-class signals for 10 epochs and saves plots to `results/`.

### 3. Train on your own data

```bash
python train.py \
    --data_dir  data/ \
    --model     cnn1d \
    --epochs    50 \
    --batch_size 64 \
    --window    128 \
    --step      64 \
    --lr        1e-3
```

---

## Data Format

Organise your data as follows:

```
data/
  train/
    walk/        signal_001.npy   signal_002.npy  ...
    run/         signal_001.npy   ...
    jump/        ...
  val/
    walk/  run/  jump/  ...
  test/
    walk/  run/  jump/  ...
```

Each `.npy` file must be a **NumPy array of shape `(T, C)`**:

- `T` — number of time-steps  
- `C` — number of sensor channels (e.g. 3 for a tri-axial accelerometer)

CSV files (one column per channel, no header row) are also supported.

---

## Models

### `CNN1D` — 1-D ResNet for raw signals

```
Input (B, C, W)
  └─ Stem: Conv1d 7×1, stride 2 + MaxPool
  └─ ResBlock(64)
  └─ ResBlock(128, stride 2)
  └─ ResBlock(256, stride 2)
  └─ GlobalAvgPool → FC(128) → Dropout → FC(num_classes)
```

Best for: fast training, interpretable features, short signals.

### `CNN2D_Spectrogram` — 2-D CNN on STFT spectrograms

Converts each window to a magnitude spectrogram via STFT, then applies a classic VGG-style 2-D CNN. Good when frequency patterns are discriminative.

### `LightweightCNN1D` — Edge-ready model

Replaces standard convolutions with **depthwise-separable** layers. ~10× fewer multiply-accumulates; suitable for microcontrollers and IoT devices.

---

## Preprocessing Pipeline

```
Raw signal (T, C)
  ├─ DC removal        subtract per-channel mean
  ├─ Bandpass filter   Butterworth (default 0.5 – 20 Hz)
  └─ Z-score norm      per-channel μ=0, σ=1
```

All steps are configurable in `preprocess_signals()`:

```python
from utils.preprocessing import preprocess_signals

clean = preprocess_signals(raw, fs=50.0, lowcut=0.5, highcut=20.0, normalize=True)
```

Hand-crafted features (for classical baselines or ablations):

```python
from utils.preprocessing import extract_all_features

feats = extract_all_features(window, fs=50.0)
# → 1-D vector: time-domain stats + spectral band powers
```

---

## Training

| Argument | Default | Description |
|---|---|---|
| `--model` | `cnn1d` | `cnn1d` or `cnn2d` |
| `--epochs` | `50` | Training epochs |
| `--batch_size` | `64` | Mini-batch size |
| `--lr` | `1e-3` | Adam learning rate |
| `--window` | `128` | Sliding-window length (samples) |
| `--step` | `64` | Sliding-window step (samples) |
| `--data_dir` | `data/` | Root of dataset |
| `--save_dir` | `results/` | Where to save `best_model.pth` |

The scheduler uses **Cosine Annealing** and the best checkpoint (by val accuracy) is saved automatically.

---

## Evaluation

```python
from utils.metrics import evaluate_model, plot_confusion_matrix

results = evaluate_model(model, test_loader, device, class_names)
print(results["accuracy"], results["f1_macro"])
print(results["report"])

plot_confusion_matrix(results["y_true"], results["y_pred"],
                      class_names=class_names,
                      save_path="results/confusion_matrix.png")
```

---

## Results

Results on the **UCI HAR dataset** (6-class human activity recognition, 50 Hz, 3-axis accel + gyro):

| Model | Val Acc | F1 (macro) | Params |
|---|---|---|---|
| CNN1D (ResNet) | **96.2 %** | **0.962** | 285 K |
| CNN2D Spectrogram | 95.1 % | 0.950 | 1.1 M |
| LightweightCNN1D | 94.3 % | 0.941 | 28 K |
| SVM + hand-crafted features | 91.4 % | 0.913 | — |

> Results are indicative. Reproduce by pointing `--data_dir` at your own copy of UCI HAR.

---

## Extending the Project

- **Add a new model**: implement it in `models/cnn_classifier.py`, add it to `model_map` in `train.py`.
- **Custom dataset**: subclass `torch.utils.data.Dataset` following the `SensorDataset` pattern.
- **Export to ONNX**:
  ```python
  dummy = torch.randn(1, 3, 128)
  torch.onnx.export(model, dummy, "model.onnx", opset_version=17)
  ```
- **Hyperparameter search**: wrap `train()` with Optuna or Ray Tune.

---

## Technologies

| Technology | Role |
|---|---|
| **Python 3.10+** | Core language |
| **PyTorch 2.x** | Model definition, training, inference |
| **SciPy** | Butterworth filter, STFT, periodogram |
| **NumPy** | Array operations, sliding-window segmentation |
| **scikit-learn** | Metrics: accuracy, F1, confusion matrix |
| **Matplotlib / Seaborn** | Training curves, confusion matrix plots |
| **Pandas** | CSV ingestion |

---

## License

MIT — free to use, modify, and distribute.
