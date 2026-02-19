"""
data.py

Dataset for Unet encoder.
Reads data csv files, splits by label (segments), runs preprocessing pipeline, computes stats and normalizes, transposes and converts to tensor.
"""

from pathlib import Path
import random

import numpy.typing as npt
import pandas as pd
import torch
from torch.utils.data import Dataset

from .preprocess import (
    apply_channel_standardizer,
    fit_channel_standardizer,
    make_windows,
    preprocess_envelope,
)
from .utils import create_df, df_xy_split, split_by_class


class EMGDataset(Dataset):
    """
    Reads csv or csvs of labeled EMG datasets, splits by class and preprocesses, then windows into training samples.
    """

    def __init__(
        self,
        csvs: tuple[str, ...] | tuple[Path, ...] | str | Path,
        window_duration_s: float,
        step_duration_s: float,
        sampling_rate: float,
        training_stats: dict[str, npt.NDArray] | None = None,
        # Augmentations (applied only when training_stats is None)
        roll_prob: float = 0.5,
        roll_max: int = 1,
        gain_prob: float = 0.5,
        gain_range: tuple[float, float] = (0.8, 1.2),
        dropout_prob: float = 0.2,
        dropout_max_channels: int = 1,
    ) -> None:
        # Load data
        df: pd.DataFrame = create_df(csvs)
        # Xy split
        emg_raw, y = npt.NDArray, npt.NDArray
        emg_raw, y = df_xy_split(df)
        # Preprocess EMG signals
        emg: npt.NDArray = preprocess_envelope(emg_raw)

        # training vs eval behavior
        self.is_train: bool = training_stats is None

        # Datset statistics, save this for later
        self.stats: dict[str, npt.NDArray] = fit_channel_standardizer(emg)
        if not self.is_train: # This dataset is an evaluation dataset, apply given training_stats
            emg = apply_channel_standardizer(emg, training_stats) # type: ignore
        else: # This dataset is a training dataset, apply self.stats
            emg = apply_channel_standardizer(emg, self.stats)

        # Split into classes
        self.data: dict[str, npt.NDArray] = split_by_class(emg, y)
        # Window into samples
        for label, data in self.data.items():
            self.data[label] = make_windows(
                x=data,
                window_duration_s=window_duration_s,
                step_duration_s=step_duration_s,
                sampling_rate=sampling_rate,
            )
        # Helpful for __len__ and __getitem__
        self.labels: list[str] = sorted(self.data.keys())
        self.label_to_id: dict[str, int] = {
            label: i for i, label in enumerate(self.labels)
        }
        self._index: list[tuple[str, int]] = []
        for label in self.labels:
            n = int(self.data[label].shape[0])
            self._index.extend((label, i) for i in range(n))

        # augmentation params
        self.roll_prob = float(roll_prob)
        self.roll_max = int(roll_max)

        self.gain_prob = float(gain_prob)
        self.gain_lo = float(gain_range[0])
        self.gain_hi = float(gain_range[1])

        self.dropout_prob = float(dropout_prob)
        self.dropout_max_channels = int(dropout_max_channels)


    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:  # type: ignore
        label, local_idx = self._index[idx]

        # self.data[label] is (num_windows, window_size, C)
        window: npt.NDArray = self.data[label][local_idx]  # (window_size, C)
        x: torch.Tensor = torch.from_numpy(window).float()
        # transpose for Conv1D (which convolves along last dim: (N, C_in, L_in) -> (N, C_out, L_out)
        x = x.transpose(0, 1)  # (C, window_size)

        # ----------------------------
        # Augmentations (train only)
        # ----------------------------
        if self.is_train:
            C = x.size(0)

            # (A) Random 1-channel roll (circular shift of channels)
            if self.roll_max > 0 and random.random() < self.roll_prob:
                k = random.randint(-self.roll_max, self.roll_max)
                if k != 0:
                    x = torch.roll(x, shifts=k, dims=0)  # roll along channel dimension

            # (B) Per-channel random gain
            if random.random() < self.gain_prob:
                gains = torch.empty((C, 1), dtype=x.dtype).uniform_(self.gain_lo, self.gain_hi)
                x = x * gains

            # (C) Channel dropout (set 1..K channels to zero)
            if self.dropout_max_channels > 0 and random.random() < self.dropout_prob:
                k = random.randint(1, min(self.dropout_max_channels, C))
                drop_idx = torch.randperm(C)[:k]
                x[drop_idx, :] = 0.0

        y: int = self.label_to_id[label]
        return x, y
