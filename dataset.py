"""
utils/dataset.py - Dataset loader with sliding-window segmentation
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset
from .preprocessing import preprocess_signals


class SensorDataset(Dataset):
    """
    Loads pre-processed sensor CSV/NPY files and returns sliding-window segments.

    Expected data layout:
        data/
          train/
            class_0/  signal_001.npy  ...
            class_1/  ...
          val/
          test/

    Each .npy file: shape (T, C)  T = timesteps, C = sensor channels.
    """

    LABEL_MAP: dict = {}  # populated at init from directory names

    def __init__(
        self,
        root: str,
        split: str = "train",
        window: int = 128,
        step: int = 64,
        normalize: bool = True,
        use_spectrogram: bool = False,
    ):
        self.root = os.path.join(root, split)
        self.window = window
        self.step = step
        self.normalize = normalize
        self.use_spectrogram = use_spectrogram

        self.samples: list[tuple[np.ndarray, int]] = []
        self._build_label_map()
        self._load_samples()

    def _build_label_map(self):
        classes = sorted(
            d for d in os.listdir(self.root) if os.path.isdir(os.path.join(self.root, d))
        )
        SensorDataset.LABEL_MAP = {c: i for i, c in enumerate(classes)}

    def _load_samples(self):
        for cls_name, label in SensorDataset.LABEL_MAP.items():
            cls_dir = os.path.join(self.root, cls_name)
            for fname in os.listdir(cls_dir):
                if not fname.endswith((".npy", ".csv")):
                    continue
                fpath = os.path.join(cls_dir, fname)
                signal = self._read_file(fpath)          # (T, C)
                signal = preprocess_signals(signal, normalize=self.normalize)
                for start in range(0, len(signal) - self.window + 1, self.step):
                    self.samples.append((signal[start : start + self.window], label))

    @staticmethod
    def _read_file(path: str) -> np.ndarray:
        if path.endswith(".npy"):
            return np.load(path).astype(np.float32)
        import pandas as pd
        return pd.read_csv(path).values.astype(np.float32)

    # ----- properties -----

    @property
    def n_channels(self) -> int:
        return self.samples[0][0].shape[1] if self.samples else 1

    @property
    def n_classes(self) -> int:
        return len(SensorDataset.LABEL_MAP)

    # ----- Dataset interface -----

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        segment, label = self.samples[idx]
        # segment: (W, C) → transpose to (C, W) for Conv1d
        x = torch.tensor(segment.T, dtype=torch.float32)
        if self.use_spectrogram:
            x = self._to_spectrogram(x)
        return x, label

    @staticmethod
    def _to_spectrogram(x: torch.Tensor) -> torch.Tensor:
        """Convert (C, W) raw signal to (C, F, T) STFT magnitude spectrogram."""
        specs = []
        for ch in x:
            stft = torch.stft(ch, n_fft=64, hop_length=16, win_length=64,
                               return_complex=True, window=torch.hann_window(64))
            specs.append(stft.abs().unsqueeze(0))
        return torch.cat(specs, dim=0)


# ---- synthetic dataset for quick testing / demo ----

class SyntheticSensorDataset(Dataset):
    """
    Generates synthetic multi-class sensor signals for unit tests and demos.
    No files needed — everything is generated on the fly.
    """

    CLASS_FREQS = [1.0, 2.5, 5.0, 8.0, 12.0, 20.0]  # Hz per class

    def __init__(self, n_samples: int = 1000, window: int = 128,
                 n_channels: int = 3, num_classes: int = 6, fs: float = 50.0):
        self.window = window
        self.n_channels = n_channels
        self.n_classes = num_classes
        self.fs = fs
        t = np.linspace(0, window / fs, window, endpoint=False)
        self.data, self.labels = [], []
        rng = np.random.default_rng(42)
        for _ in range(n_samples):
            cls = rng.integers(0, num_classes)
            freq = self.CLASS_FREQS[cls % len(self.CLASS_FREQS)]
            sig = np.stack([
                np.sin(2 * np.pi * freq * t * (ch + 1)) + rng.normal(0, 0.1, window)
                for ch in range(n_channels)
            ], axis=0).astype(np.float32)
            self.data.append(sig)
            self.labels.append(cls)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return torch.tensor(self.data[idx]), self.labels[idx]
