"""
models/cnn_classifier.py - CNN architectures for sensor signal classification
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock1D(nn.Module):
    """1D Residual block for time-series feature extraction."""

    def __init__(self, in_ch, out_ch, kernel=3, stride=1):
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel, stride=stride, padding=kernel // 2, bias=False)
        self.bn1   = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel, padding=kernel // 2, bias=False)
        self.bn2   = nn.BatchNorm1d(out_ch)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm1d(out_ch)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x))


class CNN1D(nn.Module):
    """
    1-D Convolutional Neural Network for raw time-series classification.
    Input shape: (B, C, T)  where C = sensor channels, T = window length
    """

    def __init__(self, in_channels: int = 1, num_classes: int = 6, window_size: int = 128):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1)
        )
        self.layer1 = ResidualBlock1D(64, 64)
        self.layer2 = ResidualBlock1D(64, 128, stride=2)
        self.layer3 = ResidualBlock1D(128, 256, stride=2)
        self.gap    = nn.AdaptiveAvgPool1d(1)
        self.head   = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.gap(x)
        return self.head(x)


class CNN2D_Spectrogram(nn.Module):
    """
    2-D CNN operating on Short-Time Fourier Transform (STFT) spectrograms.
    Input shape: (B, C, F, T)  where F = frequency bins, T = time frames
    """

    def __init__(self, in_channels: int = 1, num_classes: int = 6, window_size: int = 128):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1),           nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),  nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1),  nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4))
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 16, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        return self.head(self.features(x))


class LightweightCNN1D(nn.Module):
    """
    Compact CNN — suitable for edge/embedded deployment.
    Uses depthwise-separable convolutions to reduce parameter count.
    """

    def __init__(self, in_channels: int = 1, num_classes: int = 6, window_size: int = 128):
        super().__init__()

        def dw_sep(in_c, out_c, k=3):
            return nn.Sequential(
                nn.Conv1d(in_c, in_c, k, padding=k // 2, groups=in_c, bias=False),
                nn.Conv1d(in_c, out_c, 1, bias=False),
                nn.BatchNorm1d(out_c),
                nn.ReLU()
            )

        self.net = nn.Sequential(
            nn.Conv1d(in_channels, 32, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(32), nn.ReLU(),
            dw_sep(32, 64),  nn.MaxPool1d(2),
            dw_sep(64, 128), nn.MaxPool1d(2),
            dw_sep(128, 128),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        return self.net(x)
