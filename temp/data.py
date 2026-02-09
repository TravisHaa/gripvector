"""
data.py

Drop-in replacement implementing:
- loading one or many CSVs (multi-session)
- window construction (contiguous emg_index, optional label consistency)
- per-channel normalization (train stats -> used for val/test)
- EMGWindowDataset that returns (x, y) as torch tensors

Assumes CSV has at least:
- label
- Channel_1..Channel_8
Optionally:
- emg_index (recommended for strict contiguity)
"""
import os
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple, Literal, Union

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

EMG_COLS: list[str] = [f"Channel_{i}" for i in range(1, 9)]


# ------------------------- Normalization -------------------------

@dataclass
class NormalizationStats:
    emg_mean: np.ndarray  # (8,)
    emg_std: np.ndarray   # (8,)

    def to_dict(self) -> dict:
        return {
            "emg_mean": self.emg_mean.tolist(),
            "emg_std": self.emg_std.tolist(),
        }

    @staticmethod
    def from_dict(d: dict) -> "NormalizationStats":
        return NormalizationStats(
            emg_mean=np.array(d["emg_mean"], dtype=np.float32),
            emg_std=np.array(d["emg_std"], dtype=np.float32),
        )


# ------------------------- IO helpers -------------------------

def load_csv(csv_path: str) -> pd.DataFrame:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV not found: {csv_path}")
    return pd.read_csv(csv_path)


def load_and_concat_csvs(csv_paths: Union[str, List[str]]) -> pd.DataFrame:
    if isinstance(csv_paths, str):
        csv_paths = [csv_paths]
    dfs = [load_csv(p) for p in csv_paths]
    df = pd.concat(dfs, axis=0, ignore_index=True)
    return df


# ------------------------- Window indexing -------------------------

def build_valid_window_end_indices(
    df: pd.DataFrame,
    window_size: int,
    enforce_contiguous_emg_index: bool = True,
) -> np.ndarray:
    """
    Returns row positions in df that can serve as window endpoints.
    Uses df's current row order.
    """
    n = len(df)
    if n < window_size:
        return np.array([], dtype=np.int64)

    end_positions: list[int] = []
    emg_index = df["emg_index"].to_numpy() if (enforce_contiguous_emg_index and "emg_index" in df.columns) else None

    for end in range(window_size - 1, n):
        start = end - (window_size - 1)

        if emg_index is not None:
            w = emg_index[start : end + 1]
            if not np.all(np.diff(w) == 1):
                continue

        end_positions.append(end)

    return np.array(end_positions, dtype=np.int64)


def filter_window_ends_by_label_consistency(
    labels_idx: np.ndarray,
    window_end_positions: np.ndarray,
    window_size: int,
) -> np.ndarray:
    """
    Keep only windows where all labels in the window match the end label.
    """
    if window_size <= 1:
        return window_end_positions

    keep: list[int] = []
    for end in window_end_positions.tolist():
        start = end - (window_size - 1)
        w = labels_idx[start : end + 1]
        if np.all(w == w[-1]):
            keep.append(end)
    return np.array(keep, dtype=np.int64)


def compute_normalization_stats_from_frames(
    emg_frames: np.ndarray,
    normalize_emg: bool,
) -> NormalizationStats:
    """
    emg_frames: (N, 8) float32
    """
    if normalize_emg:
        emg_mean = emg_frames.mean(axis=0)
        emg_std = emg_frames.std(axis=0) + 1e-6
    else:
        emg_mean = np.zeros((8,), dtype=np.float32)
        emg_std = np.ones((8,), dtype=np.float32)

    return NormalizationStats(emg_mean=emg_mean.astype(np.float32), emg_std=emg_std.astype(np.float32))


# ------------------------- Dataset -------------------------

class EMGWindowDataset(Dataset):
    """
    Supervised dataset for EMG -> class index.

    Each item:
      x: FloatTensor (8,)
      y: LongTensor  ()
    """

    def __init__(
        self,
        df: pd.DataFrame,
        labels: List[str],
        window_size: int = 1,
        window_reduce: Literal["mean", "last"] = "mean",
        normalize_emg: bool = True,
        stats: Optional[NormalizationStats] = None,
        compute_stats_if_missing: bool = False,  # set True for train dataset
        enforce_contiguous_emg_index: bool = True,
        enforce_label_consistency: bool = True,
        drop_unlabeled: bool = True,
    ):
        super().__init__()

        if drop_unlabeled:
            df = df.copy()
            df = df[df["label"].notna()]
            df = df[df["label"] != "unlabeled"]

        # Ensure required columns
        missing = [c for c in (["label"] + EMG_COLS) if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns in dataframe: {missing}")

        self.df = df.reset_index(drop=True)
        self.labels = list(labels)
        self.window_size = int(window_size)
        self.window_reduce = window_reduce
        self.normalize_emg = bool(normalize_emg)
        self.enforce_contiguous_emg_index = bool(enforce_contiguous_emg_index)
        self.enforce_label_consistency = bool(enforce_label_consistency)

        # Stable label mapping
        self.class_to_idx: Dict[str, int] = {c: i for i, c in enumerate(self.labels)}
        unknown = sorted(set(self.df["label"].unique()) - set(self.class_to_idx.keys()))
        if unknown:
            raise ValueError(
                f"Found labels in CSV not present in config labels: {unknown}. "
                f"Config labels: {self.labels}"
            )

        # Extract arrays
        self._emg = self.df[EMG_COLS].to_numpy(dtype=np.float32)          # (N, 8)
        self._y = self.df["label"].map(self.class_to_idx).to_numpy(np.int64)  # (N,)

        # Window endpoints
        ends = build_valid_window_end_indices(
            self.df,
            window_size=self.window_size,
            enforce_contiguous_emg_index=self.enforce_contiguous_emg_index,
        )

        if self.enforce_label_consistency:
            ends = filter_window_ends_by_label_consistency(self._y, ends, self.window_size)

        self.window_end_positions = ends  # positions in df
        if len(self.window_end_positions) == 0:
            raise ValueError(
                "No valid windows found. "
                "Try lowering window_size or disabling contiguity/label-consistency checks."
            )

        # Normalization stats
        if stats is None and compute_stats_if_missing:
            # Use only frames that participate in at least one window for cleaner stats:
            # union of all window frames => from min-start to max-end is an over-approx, but ok & fast.
            max_end = int(self.window_end_positions.max())
            min_start = int(self.window_end_positions.min() - (self.window_size - 1))
            min_start = max(min_start, 0)
            frames_for_stats = self._emg[min_start : max_end + 1]
            self.stats = compute_normalization_stats_from_frames(frames_for_stats, normalize_emg=self.normalize_emg)
        elif stats is not None:
            self.stats = stats
        else:
            # If you neither passed stats nor allowed computing them, default to identity
            self.stats = compute_normalization_stats_from_frames(self._emg, normalize_emg=False)

        self._emg_mean = self.stats.emg_mean
        self._emg_std = self.stats.emg_std

    def __len__(self) -> int:
        return int(len(self.window_end_positions))

    def __getitem__(self, ind: int) -> Tuple[torch.Tensor, torch.Tensor]:
        end = int(self.window_end_positions[ind])
        start = end - (self.window_size - 1)

        window = self._emg[start : end + 1]  # (W, 8)

        if self.window_reduce == "mean":
            x = window.mean(axis=0)
        elif self.window_reduce == "last":
            x = window[-1]
        else:
            raise ValueError(f"Unknown window_reduce: {self.window_reduce}")

        # Normalize
        x = (x - self._emg_mean) / self._emg_std

        y = self._y[end]

        x_t = torch.from_numpy(x.astype(np.float32))          # (8,)
        y_t = torch.tensor(y, dtype=torch.long)               # ()

        return x_t, y_t


# ------------------------- Convenience builder -------------------------

def make_train_val_datasets(
    train_csvs: Union[str, List[str]],
    val_csvs: Union[str, List[str]],
    labels: List[str],
    window_size: int,
    window_reduce: Literal["mean", "last"] = "mean",
    normalize_emg: bool = True,
    enforce_contiguous_emg_index: bool = True,
    enforce_label_consistency: bool = True,
) -> Tuple[EMGWindowDataset, EMGWindowDataset, NormalizationStats]:
    """
    Creates (train_ds, val_ds, stats). Stats computed on train only.
    """
    train_df = load_and_concat_csvs(train_csvs)
    val_df = load_and_concat_csvs(val_csvs)

    train_ds = EMGWindowDataset(
        df=train_df,
        labels=labels,
        window_size=window_size,
        window_reduce=window_reduce,
        normalize_emg=normalize_emg,
        stats=None,
        compute_stats_if_missing=True,
        enforce_contiguous_emg_index=enforce_contiguous_emg_index,
        enforce_label_consistency=enforce_label_consistency,
    )

    val_ds = EMGWindowDataset(
        df=val_df,
        labels=labels,
        window_size=window_size,
        window_reduce=window_reduce,
        normalize_emg=normalize_emg,
        stats=train_ds.stats,
        compute_stats_if_missing=False,
        enforce_contiguous_emg_index=enforce_contiguous_emg_index,
        enforce_label_consistency=enforce_label_consistency,
    )

    return train_ds, val_ds, train_ds.stats

