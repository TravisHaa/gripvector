"""
utils.py

Helper functions
"""

from pathlib import Path

import numpy.typing as npt
import pandas as pd

from ..labeled_data_worker import EMG_COLS, LABELS


def create_df(csvs: str | tuple[str, ...] | Path | tuple[Path, ...]) -> pd.DataFrame:
    """
    Given a csv or a list of csvs, build one single DataFrame.
    """
    if isinstance(csvs, str):
        csvs: tuple[Path, ...] = (Path(csvs),)
    if isinstance(csvs, Path):
        csvs: tuple[Path, ...] = (csvs,)
    if not csvs:
        raise ValueError("No csv paths provided!")
    dfs: list[pd.DataFrame] = []
    for csv in csvs:
        if not Path(csv).exists():  # type: ignore
            raise FileNotFoundError(str(csv))
        dfs.append(pd.read_csv(csv))
    df: pd.DataFrame = pd.concat(dfs, axis=0, ignore_index=True)
    return df


def df_xy_split(
    df: pd.DataFrame, emg_cols: list[str] = EMG_COLS
) -> tuple[npt.NDArray, npt.NDArray]:
    """
    Given a DataFrame with cols [ch1, ..., ch8, label], remove all other cols and split into X, y np.Arrays.
    """
    return df[emg_cols].to_numpy(), df["label"].to_numpy()


def split_by_class(
    X: npt.NDArray, y: npt.NDArray, labels: list[str] = LABELS
) -> dict[str, npt.NDArray]:
    """
    Given data X and labels y, split it up by class and returns a dict of np.arrays.
    """
    out: dict[str, npt.NDArray] = {}
    for label in labels:
        out[label]: npt.NDArray = X[y == label]
    return out


COMPASS: dict[str, str] = {
    "FULL": "↖️⬆️↗️\n⬅️🧭➡️\n↙️⬇️↘️",
    "NEUTRAL": "      \n  🧭  \n      ",
    "FIST": "      \n  ✊  \n      ",
    "NW": "↖️    \n  🧭  \n      ",
    "N": "  ⬆️  \n  🧭  \n      ",
    "NE": "    ↗️\n  🧭  \n      ",
    "E": "      \n  🧭➡️\n      ",
    "SE": "      \n  🧭  \n    ↘️",
    "S": "      \n  🧭  \n  ⬇️  ",
    "SW": "      \n  🧭  \n↙️    ",
    "W": "      \n⬅️ 🧭  \n      ",
}
