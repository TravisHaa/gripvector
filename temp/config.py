"""
config.py

Drop-in replacement config with a couple of dataset-relevant options added:
- labels: stable class ordering (important across sessions)
- window_reduce: how to reduce a window -> feature vector for MLP
- enforce_label_consistency: optionally skip windows where label changes inside the window
- enforce_contiguous_emg_index: use emg_index for strict contiguity (recommended)
"""
from dataclasses import dataclass, asdict
from typing import Literal


@dataclass
class MLPConfig:
    # Data
    labels = ["neutral", "north", "south", "east", "west", "fist"]
    window_size: int = 1
    window_reduce: Literal["mean", "last"] = "mean"
    normalize_emg: bool = True
    enforce_contiguous_emg_index: bool = True
    enforce_label_consistency: bool = True  # skip windows crossing label transitions

    # Architecture
    hidden_sizes: list[int] | None = None

    # Training
    seed: int = 42
    batch_size: int = 256
    num_workers: int = 0
    epochs: int = 500
    lr: float = 1e-3
    weight_decay: float = 1e-4
    dropout: float = 0.5

    # Logging / checkpointing
    out_dir: str = "runs/mlp_baseline"
    run_name: str | None = None
    wandb_project: str = "gripvector-mlp"
    wandb_entity: str | None = None
    wandb_mode: str = "online"  # "online" | "offline" | "disabled"

    def __post_init__(self):
        if self.hidden_sizes is None:
            self.hidden_sizes = [512, 256, 256, 512]

        if self.window_size < 1:
            raise ValueError("window_size must be >= 1")

        # Ensure labels is a list[str]
        self.labels = list(self.labels)

    def to_dict(self):
        return asdict(self)

