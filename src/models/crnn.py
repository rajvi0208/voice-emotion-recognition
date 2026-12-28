"""CNN + BiLSTM with temporal attention for log-Mel-spectrogram classification."""

from __future__ import annotations

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """Two-layer 2D convolution block with BatchNorm, ReLU, MaxPool, and Dropout."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        pool_size: tuple[int, int] = (2, 2),
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=pool_size),
            nn.Dropout2d(p=dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class TemporalAttentionPool(nn.Module):
    """Learned weighted pooling over sequence frames."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, time_steps, hidden_dim)
        weights = torch.softmax(self.score(x), dim=1)
        return torch.sum(x * weights, dim=1)


class EmotionCRNN(nn.Module):
    """2D CNN feature extractor followed by a BiLSTM and attention pooling."""

    def __init__(
        self,
        num_classes: int,
        lstm_hidden: int = 128,
        lstm_layers: int = 2,
        dropout: float = 0.4,
    ) -> None:
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(1, 32, pool_size=(2, 2), dropout=0.1),
            ConvBlock(32, 64, pool_size=(2, 2), dropout=0.15),
            ConvBlock(64, 128, pool_size=(2, 2), dropout=0.2),
            ConvBlock(128, 256, pool_size=(2, 1), dropout=0.25),
        )

        self.rnn = nn.LSTM(
            input_size=256,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.3 if lstm_layers > 1 else 0.0,
        )
        rnn_out_dim = lstm_hidden * 2
        self.pool = TemporalAttentionPool(rnn_out_dim)
        self.classifier = nn.Sequential(
            nn.LayerNorm(rnn_out_dim),
            nn.Dropout(p=dropout),
            nn.Linear(rnn_out_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, 1, n_mels, time_frames)
        feat = self.features(x)
        # Average across remaining frequency bins -> (batch, channels, time_steps)
        feat = feat.mean(dim=2)
        seq = feat.transpose(1, 2)
        rnn_out, _ = self.rnn(seq)
        pooled = self.pool(rnn_out)
        return self.classifier(pooled)
