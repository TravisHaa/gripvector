"""
data.py

Dataset for Unet encoder.
Reads data csv files, splits by label (segments), runs preprocessing pipeline, computes stats and normalizes, transposes and converts to tensor.
"""

from pathlib import Path
import random

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch
from torch.utils.data import Dataset, ConcatDataset

from .preprocess import (
    apply_channel_standardizer,
    fit_channel_standardizer,
    make_windows,
    preprocess_envelope,
)
from .utils import create_df, df_xy_split, split_by_class
from .unet_encoder import UnetEncoderConfig
from .mlp import MLPConfig

import re
from collections import defaultdict

# expects filenames like: "[name]_sessionX_trainY.csv" and "[name]_sessionX_test.csv"
_SESSION_RE = re.compile(r"^(?P<name>.+)_session(?P<sid>\d+)_", re.IGNORECASE)


def _session_key(p: Path) -> str:
    m = _SESSION_RE.match(p.stem)
    if not m:
        raise ValueError(
            f"CSV filename does not match '[name]_session[session id]_...': {p.name}"
        )
    return f"{m.group('name')}_session{m.group('sid')}"


def _merge_stats(
    a: dict[str, npt.NDArray], b: dict[str, npt.NDArray], eps: float = 1e-6
) -> dict[str, npt.NDArray]:
    """
    Exact merge of two stats dicts produced by your patched fit_channel_standardizer:
      {"mean","std","count","sum","sq_sum"}.
    """
    ca = int(np.asarray(a["count"]).reshape(-1)[0])
    cb = int(np.asarray(b["count"]).reshape(-1)[0])
    count = ca + cb

    s = np.asarray(a["sum"], dtype=np.float64) + np.asarray(b["sum"], dtype=np.float64)
    ss = np.asarray(a["sq_sum"], dtype=np.float64) + np.asarray(
        b["sq_sum"], dtype=np.float64
    )

    mean = s / max(1, count)
    var = ss / max(1, count) - mean * mean
    var = np.maximum(var, 0.0)
    std = np.sqrt(var)
    std = np.maximum(std, eps)

    return {
        "mean": mean.astype(np.float32),
        "std": std.astype(np.float32),
        "count": np.asarray([count], dtype=np.int64),
        "sum": s.astype(np.float32),
        "sq_sum": ss.astype(np.float32),
    }


def concat_datasets(
    model_config: UnetEncoderConfig | MLPConfig,
) -> tuple[ConcatDataset, ConcatDataset, dict[str, dict[str, npt.NDArray]]]:
    """
    Drop-in replacement.

    Returns:
      (train_concat, eval_concat, norm_stats)

    norm_stats format:
      {
        "<name>_session<sid>": {"mean","std","count","sum","sq_sum"},
        ...
        "global":             {"mean","std","count","sum","sq_sum"},
      }

    Behavior:
      - Builds one EMGDataset per session for train.
      - Builds one EMGDataset per session for eval (if test CSV exists), using that
        session's TRAIN stats (per-session normalization).
      - Also produces exact GLOBAL stats merged across all training sessions.
    """

    # Expect these already normalized to tuple[Path, ...] by config.__post_init__
    train_csvs: tuple[Path, ...] = model_config.train_csvs  # type: ignore[assignment]
    eval_csvs: tuple[Path, ...] = model_config.eval_csvs  # type: ignore[assignment]

    if not train_csvs:
        raise ValueError("model_config.train_csvs is empty")
    if not eval_csvs:
        raise ValueError("model_config.eval_csvs is empty")

    # group by session
    train_by_session: dict[str, list[Path]] = defaultdict(list)
    for p in train_csvs:
        p = Path(p)
        train_by_session[_session_key(p)].append(p)

    eval_by_session: dict[str, list[Path]] = defaultdict(list)
    for p in eval_csvs:
        p = Path(p)
        eval_by_session[_session_key(Path(p))].append(Path(p))

    train_datasets: list[Dataset] = []
    eval_datasets: list[Dataset] = []

    norm_stats: dict[str, dict[str, npt.NDArray]] = {}
    global_stats: dict[str, npt.NDArray] | None = None

    for sess_key, sess_train_paths in sorted(train_by_session.items()):
        # ---- train dataset for this session ----
        train_set = EMGDataset(
            csvs=tuple(sorted(sess_train_paths)),
            window_duration_s=float(model_config.window_duration_s),
            step_duration_s=float(model_config.step_duration_s),
            sampling_rate=float(model_config.sampling_rate),
            training_stats=None,
        )
        train_datasets.append(train_set)

        # store per-session stats (full dict)
        sess_stats = train_set.stats
        required = {"mean", "std", "count", "sum", "sq_sum"}
        missing = required.difference(sess_stats.keys())
        if missing:
            raise ValueError(
                f"train_set.stats for {sess_key} missing keys {missing}. "
                f"Did you patch fit_channel_standardizer to return count/sum/sq_sum?"
            )

        # keep a (serialization-friendly) copy
        norm_stats[sess_key] = {
            "mean": np.asarray(sess_stats["mean"], dtype=np.float32).copy(),
            "std": np.asarray(sess_stats["std"], dtype=np.float32).copy(),
            "count": np.asarray(sess_stats["count"], dtype=np.int64).copy(),
            "sum": np.asarray(sess_stats["sum"], dtype=np.float32).copy(),
            "sq_sum": np.asarray(sess_stats["sq_sum"], dtype=np.float32).copy(),
        }

        # merge into global exactly
        if global_stats is None:
            global_stats = norm_stats[sess_key]
        else:
            global_stats = _merge_stats(global_stats, norm_stats[sess_key])

        # ---- eval dataset for this session (if present) ----
        sess_eval_paths = eval_by_session.get(sess_key, [])
        if sess_eval_paths:
            eval_set = EMGDataset(
                csvs=tuple(sorted(sess_eval_paths)),
                window_duration_s=float(model_config.window_duration_s),
                step_duration_s=float(model_config.step_duration_s),
                sampling_rate=float(model_config.sampling_rate),
                # training_stats=sess_stats,  # IMPORTANT: per-session normalization
                training_stats=global_stats,  # Global stats more realistic
            )
            eval_datasets.append(eval_set)

    if not train_datasets:
        raise ValueError("No train datasets were built (check filenames/paths).")
    if not eval_datasets:
        raise ValueError(
            "No eval datasets were built. Did your eval CSVs match the session naming scheme?"
        )

    if global_stats is None:
        raise RuntimeError("Internal error: global_stats is None after building train sets.")
    norm_stats["global"] = global_stats

    return ConcatDataset(train_datasets), ConcatDataset(eval_datasets), norm_stats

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
