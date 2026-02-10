"""
data.py

Dataset for Unet encoder.
Reads data csv files, splits by label (segments), runs preprocessing pipeline, computes stats and normalizes, transposes and converts to tensor.
"""

import os
from dataclasses import dataclass
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

EMG_COLS: list[str] = [f"ch{i}" for i in range(1, 9)]

class EMGDataset(Dataset):
    """ """

    def __init__(self) -> None:
        """ """
        raise NotImplementedError

    def __len__(self) -> int:
        """ """
        raise NotImplementedError

    def __getitem(self, id: int) -> torch.Tensor:
        """ """
        raise NotImplementedError
