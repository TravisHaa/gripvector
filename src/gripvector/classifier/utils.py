"""
utils.py

Helper functions
"""

from pathlib import Path
import numpy.typing as npt
import pandas as pd
from ..labeled_data_worker import LABELS


def create_df(csvs: str | list[str] | Path | list[Path]) -> pd.DataFrame:
    """
    """
    if isinstance(csvs, str):
        csvs: list[Path] = [Path(csvs)]
    if isinstance(csvs, Path):
        csvs: list[Path] = [csvs]
    if not csvs:
        raise ValueError("No csv paths provided!")
    dfs: list[pd.DataFrame] = []
    for csv in csvs:
        if not csv.exists():
            raise FileNotFoundError(str(csv))
        dfs.append(pd.read_csv(csv))
    df: pd.DataFrame = pd.concat(dfs, axis=0, ignore_index=True)
    return df


def split_df_by_class(df: pd.DataFrame, emg_cols: list[str], labels: list[str] = LABELS) -> dict[str, npt.NDArray]:
    """
    df: DataFrame with cols [ch1, ..., ch8, label]
    """
    out: dict[str, npt.NDArray] = {}
    raw_df: pd.DataFrame = df[emg_cols + ["label"]]
    for label in labels:
        out[label]: npt.NDArray = raw_df[raw_df["label"] == label][emg_cols].to_numpy()
    return out


