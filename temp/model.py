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

