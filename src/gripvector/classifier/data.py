"""
data.py

Dataset for Unet encoder.
Reads data csv files, splits by label (segments), runs preprocessing pipeline, computes stats and normalizes, transposes and converts to tensor.
"""

from pathlib import Path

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
    ) -> None:
        # Load data
        df: pd.DataFrame = create_df(csvs)
        # Xy split
        emg_raw, y = npt.NDArray, npt.NDArray
        emg_raw, y = df_xy_split(df)
        # Preprocess EMG signals
        emg: npt.NDArray = preprocess_envelope(emg_raw)

        # Datset statistics, save this for later
        self.stats: dict[str, npt.NDArray] = fit_channel_standardizer(emg)
        if training_stats: # This dataset is an evaluation dataset, apply given training_stats
            emg = apply_channel_standardizer(emg, training_stats)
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

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:  # type: ignore
        label, local_idx = self._index[idx]

        # self.data[label] is (num_windows, window_size, C)
        window: npt.NDArray = self.data[label][local_idx]  # (window_size, C)
        x: torch.Tensor = torch.from_numpy(window).float()
        # transpose for Conv1D (which convolves along last dim: (N, C_in, L_in) -> (N, C_out, L_out)
        x = x.transpose(0, 1)  # (C, window_size)

        y: int = self.label_to_id[label]
        return x, y
