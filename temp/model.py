import torch
import torch.nn as nn
import torch.nn.functional as F

# -------------------------
# Helpers
# -------------------------

class ConvBNAct(nn.Module):
    """
    1D Conv over time. Input:  (B, Cin, T)
                   Output: (B, Cout, T')  where T' depends on stride/padding
    """
    def __init__(self, cin, cout, k=5, stride=1, dilation=1):
        super().__init__()
        pad = (k // 2) * dilation  # "same-ish" padding for odd k
        self.conv = nn.Conv1d(cin, cout, kernel_size=k, stride=stride,
                              dilation=dilation, padding=pad, bias=False)
        self.bn = nn.BatchNorm1d(cout)
        self.act = nn.GELU()

    def forward(self, x):
        # x: (B, Cin, T)
        x = self.conv(x)  # (B, Cout, T')  (T' ~ ceil(T/stride) if padding "same-ish")
        x = self.bn(x)    # (B, Cout, T')
        x = self.act(x)   # (B, Cout, T')
        return x


class ResBlock(nn.Module):
    """
    Residual block that preserves time length (stride=1).
    Input/Output: (B, C, T)
    """
    def __init__(self, c, k=5, dilation=1):
        super().__init__()
        self.f = nn.Sequential(
            ConvBNAct(c, c, k=k, stride=1, dilation=dilation),
            ConvBNAct(c, c, k=k, stride=1, dilation=dilation),
        )

    def forward(self, x):
        # x: (B, C, T)
        return x + self.f(x)  # (B, C, T)


# -------------------------
# Model
# -------------------------

class EMG_UNetish_Classifier(nn.Module):
    """
    Input:  emg (B, 8, T)
    Output: logits (B, K)
    """

    def __init__(self, num_classes: int, in_ch: int = 8, base: int = 32):
        super().__init__()

        # ---- Stem ----
        # (B, 8, T) -> (B, base, T)
        self.stem = nn.Sequential(
            ConvBNAct(in_ch, base, k=7, stride=1),
            ResBlock(base, k=5, dilation=1),
        )

        # ---- Encoder (downsample in time) ----
        # Down1: stride=2 halves time length
        # (B, base, T) -> (B, 2*base, T/2)
        self.enc1 = nn.Sequential(
            ConvBNAct(base, 2*base, k=5, stride=2),
            ResBlock(2*base, k=5, dilation=1),
        )

        # (B, 2*base, T/2) -> (B, 4*base, T/4)
        self.enc2 = nn.Sequential(
            ConvBNAct(2*base, 4*base, k=5, stride=2),
            ResBlock(4*base, k=5, dilation=2),   # dilation grows receptive field
        )

        # (B, 4*base, T/4) -> (B, 8*base, T/8)
        self.enc3 = nn.Sequential(
            ConvBNAct(4*base, 8*base, k=5, stride=2),
            ResBlock(8*base, k=5, dilation=4),
        )

        # ---- Bottleneck (no more downsampling) ----
        # (B, 8*base, T/8) -> (B, 8*base, T/8)
        self.bottleneck = nn.Sequential(
            ResBlock(8*base, k=5, dilation=4),
            ResBlock(8*base, k=5, dilation=8),
        )

        # ---- Classification head ----
        # Global pooling collapses time: (B, C, T') -> (B, C)
        self.head = nn.Sequential(
            nn.Linear(8*base, 4*base),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(4*base, num_classes),
        )

    def forward(self, emg):
        """
        emg: (B, 8, T)
        """
        x0 = self.stem(emg)      # (B, base,     T)

        x1 = self.enc1(x0)       # (B, 2*base,   T/2)
        x2 = self.enc2(x1)       # (B, 4*base,   T/4)
        x3 = self.enc3(x2)       # (B, 8*base,   T/8)

        xb = self.bottleneck(x3) # (B, 8*base,   T/8)

        # Global average pooling over time dimension
        # xb.mean(dim=-1): (B, 8*base)
        feat = xb.mean(dim=-1)   # (B, 8*base)

        logits = self.head(feat) # (B, K)
        return logits

"""
model.py

Minimal MLP classifier for EMG -> class probabilities.

- Input: (B, 8) float32 (already window-reduced + normalized by the dataset)
- Output: logits (B, num_classes)
- Use torch.softmax(logits, dim=-1) for probabilities at inference time.
- Train with nn.CrossEntropyLoss (expects logits + integer class indices).

Designed to match config.py + data.py from earlier messages.
"""
from __future__ import annotations

from dataclasses import asdict
from typing import Iterable, List, Optional

import torch
import torch.nn as nn


class MLP(nn.Module):
    def __init__(
        self,
        in_dim: int,
        num_classes: int,
        hidden_sizes: List[int],
        dropout: float = 0.1,
    ):
        super().__init__()
        if in_dim <= 0:
            raise ValueError("in_dim must be > 0")
        if num_classes <= 1:
            raise ValueError("num_classes must be > 1")
        if not hidden_sizes:
            raise ValueError("hidden_sizes must be a non-empty list")

        layers: List[nn.Module] = []
        prev = in_dim
        for h in hidden_sizes:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU(inplace=True))
            if dropout and dropout > 0:
                layers.append(nn.Dropout(p=float(dropout)))
            prev = h

        self.backbone = nn.Sequential(*layers)
        self.head = nn.Linear(prev, num_classes)

        self.in_dim = in_dim
        self.num_classes = num_classes
        self.hidden_sizes = hidden_sizes
        self.dropout = float(dropout)

        self._init_weights()

    def _init_weights(self):
        # Reasonable defaults for ReLU MLPs
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, in_dim) or (in_dim,)
        returns logits: (B, num_classes)
        """
        if x.dim() == 1:
            x = x.unsqueeze(0)
        if x.size(-1) != self.in_dim:
            raise ValueError(f"Expected last dim {self.in_dim}, got {x.size(-1)}")

        z = self.backbone(x)
        logits = self.head(z)
        return logits

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """
        Returns probabilities (softmax) over classes.
        """
        self.eval()
        logits = self.forward(x)
        return torch.softmax(logits, dim=-1)

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """
        Returns predicted class indices (argmax).
        """
        probs = self.predict_proba(x)
        return probs.argmax(dim=-1)


def build_model_from_config(cfg) -> MLP:
    """
    Convenience constructor that expects your MLPConfig object.

    Assumes:
      - input dim is 8 (window_reduce outputs 8 channels)
      - num_classes = len(cfg.labels)
      - hidden sizes in cfg.hidden_sizes
      - dropout in cfg.dropout
    """
    in_dim = 8
    num_classes = len(cfg.labels)
    hidden_sizes = list(cfg.hidden_sizes)
    dropout = float(cfg.dropout)
    return MLP(in_dim=in_dim, num_classes=num_classes, hidden_sizes=hidden_sizes, dropout=dropout)


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    """
    Returns number of parameters.
    """
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


def make_optimizer(cfg, model: nn.Module) -> torch.optim.Optimizer:
    """
    Minimal AdamW optimizer builder using cfg.lr and cfg.weight_decay.
    """
    return torch.optim.AdamW(model.parameters(), lr=float(cfg.lr), weight_decay=float(cfg.weight_decay))


def make_loss_fn() -> nn.Module:
    """
    Cross entropy over logits, targets are integer class indices.
    """
    return nn.CrossEntropyLoss()

