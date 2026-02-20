"""
__init__.py
"""

from .classifier.data import EMGDataset, concat_datasets
from .classifier.preprocess import (
    apply_channel_standardizer,
    fit_channel_standardizer,
    make_windows,
    preprocess_envelope,
)
from .classifier.utils import create_df, df_xy_split, split_by_class, COMPASS
from .classifier.train import train
from .classifier.config import TrainingConfig, UnetEncoderConfig, MLPConfig
from .classifier.mlp import MLP
from .classifier.unet_encoder import UnetEncoder
from .data_worker import record_static_holds_raw_with_countdown
from .hardware import Myo, emg_mode
from .labeled_data_worker import EMG_COLS, LABELS, record_labeled_dataset

_EXPORTS = (
    emg_mode,
    Myo,
    record_labeled_dataset,
    record_static_holds_raw_with_countdown,
    LABELS,
    EMG_COLS,
    preprocess_envelope,
    make_windows,
    fit_channel_standardizer,
    apply_channel_standardizer,
    create_df,
    df_xy_split,
    split_by_class,
    EMGDataset,
    train,
    TrainingConfig,
    UnetEncoderConfig,
    UnetEncoder,
    MLPConfig,
    MLP,
    COMPASS,
    concat_datasets,
)

# Only public-facing API goes here
# This is for `from gripvector import *`
__all__ = []
