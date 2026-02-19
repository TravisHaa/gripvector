"""
config.py

"""
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
import torch.nn as nn


@dataclass
class TrainingConfig:
    """
    A config class for model training.
    """
    # Training
    num_epochs: int = 5
    batch_size: int = 64
    seed: int = 42
    lr: float = 1e-4
    weight_decay: float = 1e-3
    grad_clip: float | None = None
    device: str = "cuda"

    # Logging
    run_dir: str | Path = "runs"
    wandb: bool = True
    wandb_project: str | None = "gripvector"
    log_every: int = 50


@dataclass
class MLPConfig:
    # Architecture
    layer_dims: tuple[int, ...]
    activation: nn.Module | None = None
    dropout: float = 0.0
    activate_last: bool = False
    # Data
    train_csvs: tuple[str, ...] | tuple[Path, ...] | str | Path = ""
    eval_csvs: tuple[str, ...] | tuple[Path, ...] | str | Path = ""
    window_duration_s: float | None = None
    step_duration_s: float | None = None
    sampling_rate: float | None = None
    num_classes: int | None = None


@dataclass
class UnetEncoderConfig:
    """
    Config class for Unet Encoder model.
    """
    # Data
    train_csvs: tuple[str, ...] | tuple[Path, ...] | str | Path = ""
    eval_csvs: tuple[str, ...] | tuple[Path, ...] | str | Path = ""
    window_duration_s: float = 0.25
    step_duration_s: float = 0.10
    sampling_rate: float = 200.0
    # Augmentations (applied only when training_stats is None)
    # roll_prob: float = 0.5
    # roll_max: int = 1
    # gain_prob: float = 0.5
    # gain_range: tuple[float, float] = (0.8, 1.2)
    # dropout_prob: float = 0.2
    # dropout_max_channels: int = 1

    # Architecture
    num_classes: int = 6
    Cin: int = 8
    base: int = 32
    mlp_hidden_dims: tuple[int, ...] = (128,)
    dropout: float = 0.2
    activation: nn.Module = nn.GELU()


    def __post_init__(self) -> None:
        def to_path_list(x) -> list[Path]:
            if x is None or x == "":
                return []

            # Single path
            if isinstance(x, (str, Path)):
                return [Path(x)]

            # Iterable of paths
            if isinstance(x, Iterable):
                return [Path(p) for p in x]

            raise TypeError(
                f"Unsupported type for csv paths: {type(x)}"
            )

        # Normalize to list[Path]
        self.train_csvs = to_path_list(self.train_csvs) # type: ignore
        self.eval_csvs = to_path_list(self.eval_csvs) # type: ignore
