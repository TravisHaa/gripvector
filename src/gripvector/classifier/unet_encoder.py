"""
unet_encoder.py

Unet style encoder for EMG -> Class probs

- Input: (Batch, 8, Timesteps)
- Output: (Batch, Num_classes)
"""

import torch
from torch import Tensor
import torch.nn as nn
from .mlp import MLP


class ConvBlock(nn.Module):
    """
    1D time convolution
    - Input: (Batch, Channels_in, Timesteps)
    - Output: (Batch, Channels_out, Padded_timesteps)
    """

    def __init__(
        self, cin: int, cout: int, k: int = 5, stride: int = 1, dilation: int = 1
    ) -> None:
        super().__init__()
        pad: int = (k // 2) * dilation
        self.conv: nn.Module = nn.Conv1d(
            cin,
            cout,
            kernel_size=k,
            stride=stride,
            dilation=dilation,
            padding=pad,
            bias=False,
        )
        self.bn: nn.Module = nn.BatchNorm1d(cout)
        self.act: nn.Module = nn.GELU()

    def forward(self, x: Tensor) -> Tensor:
        # input: (B, Cin, T)
        x = self.conv(x)  # (B, Cout, T')
        x = self.bn(x)  # (B, Cout, T')
        x = self.act(x)  # (B, Cout, T')
        return x


class ResBlock(nn.Module):
    """
    Residual connection that preserves timesteps (stride=1)
    Input: (B, C, T)
    Output: (B, C, T)
    """

    def __init__(self, c: int, k: int = 5, dilation: int = 1) -> None:
        super().__init__()
        self.f: nn.Module = nn.Sequential(
            ConvBlock(c, c, k=k, stride=1, dilation=dilation),
            ConvBlock(c, c, k=k, stride=1, dilation=dilation),
        )

    def forward(self, x: Tensor) -> Tensor:
        # Input: (B, C, T)
        return x + self.f(x)  # (B, C, T)


class UnetEncoder(nn.Module):
    """
    U-Net inspired encoder network.
    Input:  (Batch, 8, Timesteps)
    - Stem: (B, base, T)
    - Enc1: (B, 2*base, T/2)
    - Enc2: (B, 4*base, T/4)
    - Enc3: (B, 8*base, T/8)
    - Bottleneck: (B, 8*base, T/8)
    - Pool: (B, 8*base)
    Output: (B, Num_classes)
    """

    def __init__(
        self,
        num_classes: int = 6,
        Cin: int = 8,
        base: int = 32,
        mlp_hidden_dims: list[int] = [128],
        activation: nn.Module | None = None,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()

        # Stem (B, Cin, T) -> (B, base, T)
        self.stem: nn.Module = nn.Sequential(
            ConvBlock(Cin, base, k=7, stride=1), ResBlock(base, k=5, dilation=1)
        )
        # Encoders (B, base, T) -> (B, 2*b, T/2) -> (B, 4*b, T/4) -> (B, 8*b, T/8)
        # encreasing dilation grows receptive field
        self.enc1: nn.Module = nn.Sequential(
            ConvBlock(base, 2 * base, k=5, stride=2),
            ResBlock(2 * base, k=5, dilation=1),
        )
        self.enc2: nn.Module = nn.Sequential(
            ConvBlock(2 * base, 4 * base, k=5, stride=2),
            ResBlock(4 * base, k=5, dilation=2),
        )
        self.enc3: nn.Module = nn.Sequential(
            ConvBlock(4 * base, 8 * base, k=5, stride=2),
            ResBlock(8 * base, k=5, dilation=4),
        )
        # Bottleneck (B, 8*b, T/8) -> (B, 8*B, T/8)
        self.bottleneck: nn.Module = nn.Sequential(
            ResBlock(8 * base, k=5, dilation=4), ResBlock(8 * base, k=5, dilation=8)
        )
        # Global Avg Pooling (B, 8*b) (inplemented in self.forward)
        # Classification head (B, 8*b) -> (B, num_classes)
        self.head: MLP = MLP(
            layer_dims=[8 * base] + mlp_hidden_dims + [num_classes],
            activation=activation,
            dropout=dropout,
        )

    def forward(self, emg: Tensor) -> Tensor:
        # Stem
        x0: Tensor = self.stem(emg)
        # Encoders
        x1: Tensor = self.enc1(x0)
        x2: Tensor = self.enc2(x1)
        x3: Tensor = self.enc3(x2)
        # Bottleneck
        xb: Tensor = self.bottleneck(x3)
        # Pooling
        feat: Tensor = xb.mean(dim=-1)
        # Classification
        logits: Tensor = self.head(feat)
        return logits


def adamw_param_groups(model: nn.Module, weight_decay: float):
    """
    For CNN/U-Net-ish models, it’s common to apply weight decay only to “real weights” (Conv/Linear weights), and not to biases and BatchNorm / LayerNorm scale/shift parameters.
    """
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        # common heuristic: no decay for biases and norm parameters
        if name.endswith(".bias") or "bn" in name.lower() or "norm" in name.lower():
            no_decay.append(p)
        else:
            decay.append(p)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
