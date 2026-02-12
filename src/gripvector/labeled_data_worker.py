"""
myo_labeled_recorder.py

Drop-in replacement that adds metadata helpful for multi-session datasets:
- session_id: string you pass in (e.g. "2026-02-04_a" or UUID)
- segment_id: integer, increments once per label block (per “prompt”)
- emg_index: integer, increments per EMG frame (contiguity checks / windowing)
- segment_elapsed_s: seconds since start of the current segment (optional but useful)

This makes it easy to concatenate CSVs from multiple recording sessions and
still enforce contiguity + (optional) label consistency when building windows.
"""

import os
import time
import uuid
from dataclasses import dataclass
from typing import Callable, List, Optional

import pandas as pd

from .hardware import Myo

LABELS = ["neutral", "north", "south", "east", "west", "fist"]
EMG_COLS: list[str] = [f"ch{i}" for i in range(1, 9)]


@dataclass
class EmgSample:
    timestamp: float
    session_id: str
    segment_id: int
    segment_elapsed_s: float
    emg_index: int
    label: str
    emg: List[int]  # length 8


class MyoRecorder:
    """
    Connects to Myo, buffers EMG samples, and writes them to CSV with metadata.
    """

    def __init__(self, mode: str = "emg", session_id: Optional[str] = None):
        self.mode = mode
        self.myo = Myo(mode=mode)
        self.samples: List[EmgSample] = []
        self._label_provider: Optional[Callable[[], str]] = None

        # Metadata/state for multi-session + segmentation
        self.session_id = (
            session_id or time.strftime("%Y-%m-%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
        )
        self.segment_id = 0
        self._segment_start_time: Optional[float] = None
        self._emg_index = 0

    def connect(self):
        self.myo.connect()

        # Attach handlers
        self.myo.add_emg_handler(self._on_emg)
        self.myo.add_battery_handler(self._on_battery)

        # Visual/haptic feedback
        self.myo.set_leds([0, 128, 0], [0, 128, 0])
        self.myo.vibrate(1)

    def set_label_provider(self, fn: Callable[[], str]):
        """fn() should return the current label as a string."""
        self._label_provider = fn

    def start_new_segment(self):
        """
        Call this once per label block (e.g. after you prompt the user).
        """
        self.segment_id += 1
        self._segment_start_time = time.time()

    def _on_emg(self, emg, movement):
        label = self._label_provider() if self._label_provider else "unlabeled"
        now = time.time()

        if self._segment_start_time is None:
            # If user forgot to call start_new_segment(), we still record sensibly
            self._segment_start_time = now

        seg_elapsed = now - self._segment_start_time

        self.samples.append(
            EmgSample(
                timestamp=now,
                session_id=self.session_id,
                segment_id=self.segment_id,
                segment_elapsed_s=float(seg_elapsed),
                emg_index=self._emg_index,
                label=label,
                emg=list(emg),
            )
        )
        self._emg_index += 1

    def _on_battery(self, bat):
        print("Battery level:", bat)

    def run_for_seconds(self, seconds: int):
        start = time.time()
        last_printed = seconds + 1

        print("Recording...\nSeconds remaining:")
        while True:
            elapsed = int(time.time() - start)
            remaining = seconds - elapsed

            if remaining < last_printed and remaining >= 0:
                print(f"\t{remaining}/{seconds}...")
                last_printed = remaining

            if time.time() - start < seconds:
                self.myo.run()
            else:
                break

        print("Finished collecting.")
        print(f"Collection time: {time.time() - start:.2f}s")
        print(f"{len(self.samples)} frames collected")

    def to_dataframe(self) -> pd.DataFrame:
        cols = [
            "timestamp",
            "session_id",
            "segment_id",
            "segment_elapsed_s",
            "emg_index",
            "label",
        ] + [f"Channel_{i}" for i in range(1, 9)]
        rows = [
            [
                s.timestamp,
                s.session_id,
                s.segment_id,
                s.segment_elapsed_s,
                s.emg_index,
                s.label,
                *s.emg,
            ]
            for s in self.samples
        ]
        return pd.DataFrame(rows, columns=cols)

    def save_csv(self, filepath: str, append: bool = False):
        df = self.to_dataframe()
        os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)

        if append and os.path.exists(filepath):
            df.to_csv(filepath, index=False, mode="a", header=False)
        else:
            df.to_csv(filepath, index=False)

        print("CSV Saved at:", filepath)
        print("session_id:", self.session_id)


class LabelSession:
    """
    Manages the current label displayed in terminal and provides it to the recorder.
    """

    def __init__(self, labels: List[str]):
        self.labels = labels
        self.current_index = 0

    @property
    def current_label(self) -> str:
        return self.labels[self.current_index]

    def set_label(self, label: str):
        if label not in self.labels:
            raise ValueError(f"Unknown label '{label}'. Valid: {self.labels}")
        self.current_index = self.labels.index(label)

    def show_prompt(self):
        print("\n" + "=" * 60)
        print(f"CURRENT CLASS: {self.current_label.upper()}")
        print("Please perform this gesture now.")
        print("=" * 60 + "\n")

    def label_provider(self) -> str:
        return self.current_label


def record_labeled_dataset(
    mode: str,
    output_csv: str,
    seconds_per_class: int = 10,
    rest_seconds: int = 2,
    session_id: Optional[str] = None,
    append: bool = False,
):
    """
    Cycles through LABELS, records each class for seconds_per_class, and saves one CSV.

    Multi-session friendly:
    - session_id is stored as a column on every row
    - segment_id increments per label block (useful for train/val splits and sanity checks)
    - emg_index increments per frame for contiguity checks
    """
    session = LabelSession(LABELS)
    recorder = MyoRecorder(mode=mode, session_id=session_id)
    recorder.set_label_provider(session.label_provider)

    print(f"Connecting Myo in mode='{mode}'...")
    recorder.connect()

    print(f"Will record {len(LABELS)} classes, {seconds_per_class}s each.")
    for label in LABELS:
        session.set_label(label)
        session.show_prompt()

        if rest_seconds > 0:
            print(f"Get ready... recording starts in {rest_seconds}s")
            time.sleep(rest_seconds)

        recorder.start_new_segment()
        recorder.run_for_seconds(seconds_per_class)

    recorder.save_csv(output_csv, append=append)


# Example usage:
# record_labeled_dataset(mode="emg", output_csv="data/myo_labeled.csv", seconds_per_class=8, rest_seconds=2)
# record_labeled_dataset(mode="emg", output_csv="data/myo_labeled.csv", seconds_per_class=8, rest_seconds=2,
#                        session_id="2026-02-04_a", append=True)
