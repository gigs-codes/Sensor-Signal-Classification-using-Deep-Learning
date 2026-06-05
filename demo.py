"""
demo.py - Quick demo using synthetic data (no real dataset required)
"""

import torch
import numpy as np
from torch.utils.data import DataLoader
from models.cnn_classifier import CNN1D, LightweightCNN1D
from utils.dataset import SyntheticSensorDataset
from utils.metrics import evaluate_model, plot_confusion_matrix, plot_training_curves
import torch.nn as nn
import os


def run_demo(epochs: int = 10, batch_size: int = 64):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ── Data ──────────────────────────────────────────
    train_ds = SyntheticSensorDataset(n_samples=2000, window=128, n_channels=3, num_classes=6)
    val_ds   = SyntheticSensorDataset(n_samples=500,  window=128, n_channels=3, num_classes=6)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size)

    # ── Model ─────────────────────────────────────────
    model = CNN1D(in_channels=3, num_classes=6, window_size=128).to(device)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    # ── Train loop ─────────────────────────────────────
    for epoch in range(1, epochs + 1):
        model.train()
        t_loss, t_correct, t_total = 0, 0, 0
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(X)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            t_loss += loss.item() * X.size(0)
            t_correct += (out.argmax(1) == y).sum().item()
            t_total += X.size(0)

        model.eval()
        v_loss, v_correct, v_total = 0, 0, 0
        with torch.no_grad():
            for X, y in val_loader:
                X, y = X.to(device), y.to(device)
                out = model(X)
                v_loss += criterion(out, y).item() * X.size(0)
                v_correct += (out.argmax(1) == y).sum().item()
                v_total += X.size(0)

        t_acc = t_correct / t_total
        v_acc = v_correct / v_total
        history["train_loss"].append(t_loss / t_total)
        history["val_loss"].append(v_loss / v_total)
        history["train_acc"].append(t_acc)
        history["val_acc"].append(v_acc)
        print(f"Epoch {epoch:2d}/{epochs}  train_acc={t_acc:.3f}  val_acc={v_acc:.3f}")

    # ── Evaluation ────────────────────────────────────
    class_names = [f"Class_{i}" for i in range(6)]
    results = evaluate_model(model, val_loader, device, class_names)
    print(f"\nFinal Val Accuracy : {results['accuracy']:.4f}")
    print(f"F1 (macro)         : {results['f1_macro']:.4f}")
    print("\nClassification Report:")
    print(results["report"])

    os.makedirs("results", exist_ok=True)
    plot_confusion_matrix(results["y_true"], results["y_pred"],
                          class_names=class_names,
                          save_path="results/confusion_matrix.png")
    plot_training_curves(history, save_path="results/training_curves.png")
    print("\nDemo complete. Check results/ folder for plots.")


if __name__ == "__main__":
    run_demo(epochs=10)
