"""
utils/metrics.py - Evaluation metrics, confusion matrix, and benchmark utilities
"""

import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    accuracy_score,
)
import matplotlib.pyplot as plt
import seaborn as sns
import os


# ──────────────────────────────────────────────
#  Model evaluation
# ──────────────────────────────────────────────

@torch.no_grad()
def evaluate_model(model, loader: DataLoader, device=None, class_names=None):
    """
    Full evaluation: accuracy, F1, and classification report.

    Returns:
        dict with keys: accuracy, f1_macro, f1_weighted, report, y_true, y_pred
    """
    if device is None:
        device = next(model.parameters()).device
    model.eval()
    y_true, y_pred = [], []
    for X, y in loader:
        X = X.to(device)
        preds = model(X).argmax(1).cpu().numpy()
        y_pred.extend(preds)
        y_true.extend(y.numpy())

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    return {
        "accuracy":    accuracy_score(y_true, y_pred),
        "f1_macro":    f1_score(y_true, y_pred, average="macro"),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted"),
        "report":      classification_report(y_true, y_pred, target_names=class_names),
        "y_true":      y_true,
        "y_pred":      y_pred,
    }


# ──────────────────────────────────────────────
#  Plots
# ──────────────────────────────────────────────

def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names=None,
    save_path: str = "results/confusion_matrix.png",
    normalize: bool = True,
):
    cm = confusion_matrix(y_true, y_pred)
    if normalize:
        cm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    fmt = ".2f" if normalize else "d"

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt=fmt, cmap="Blues", ax=ax,
                xticklabels=class_names, yticklabels=class_names)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title("Confusion Matrix" + (" (Normalized)" if normalize else ""))
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Confusion matrix saved → {save_path}")


def plot_training_curves(
    history: dict,
    save_path: str = "results/training_curves.png",
):
    """
    Plot loss and accuracy curves from training history.

    Args:
        history: dict with lists: train_loss, val_loss, train_acc, val_acc
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history["train_loss"], label="Train")
    axes[0].plot(history["val_loss"],   label="Val")
    axes[0].set_title("Loss"); axes[0].set_xlabel("Epoch")
    axes[0].legend(); axes[0].grid(True, alpha=0.3)

    axes[1].plot(history["train_acc"], label="Train")
    axes[1].plot(history["val_acc"],   label="Val")
    axes[1].set_title("Accuracy"); axes[1].set_xlabel("Epoch")
    axes[1].legend(); axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Training curves saved → {save_path}")


def plot_signal_with_prediction(
    signal: np.ndarray,
    true_label: str,
    pred_label: str,
    fs: float = 50.0,
    save_path: str = "results/sample_signal.png",
):
    """Visualise a single signal window with true vs predicted labels."""
    t = np.arange(len(signal)) / fs
    fig, ax = plt.subplots(figsize=(10, 3))
    for ch in range(signal.shape[-1]):
        ax.plot(t, signal[:, ch], alpha=0.7, label=f"Ch {ch}")
    color = "green" if true_label == pred_label else "red"
    ax.set_title(f"True: {true_label}  |  Pred: {pred_label}", color=color, fontsize=13)
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Amplitude")
    ax.legend(loc="upper right"); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
