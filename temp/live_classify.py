"""
live_classify.py

Live EMG classification from a Myo armband:
- Loads the trained checkpoint (best.pt/last.pt) produced by train.py
- Connects to Myo, buffers EMG frames
- Builds a window (size = cfg.window_size), reduces it (mean/last),
  normalizes with saved stats, runs the MLP, prints predicted class + probs live.
- Overwrites the previous line so the terminal does not clutter.

Usage:
  python live_classify.py --ckpt runs/mlp_baseline/best.pt
  python live_classify.py --ckpt runs/mlp_baseline/best.pt --device cpu

Notes:
- Requires your .hardware.Myo interface.
- Assumes EMG handler receives (emg, movement) and emg is iterable length 8.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import deque
from typing import Deque, Optional, Tuple

import numpy as np
import torch

from gripvector import MLP, Myo, emg_mode

EMG_DIM = 8


def _print_overwrite(line: str):
    # Clear line + carriage return, then print without newline
    # Pads with spaces so shorter lines overwrite longer previous output.
    width = 120
    sys.stdout.write("\r" + line.ljust(width))
    sys.stdout.flush()


def load_checkpoint(ckpt_path: str, device: torch.device) -> Tuple[MLP, dict]:
    ckpt = torch.load(ckpt_path, map_location=device)

    cfg = ckpt.get("config", {})
    labels = ckpt.get("labels", None)
    if labels is None:
        raise ValueError("Checkpoint missing 'labels'.")

    hidden_sizes = cfg.get("hidden_sizes", [512, 512, 512])
    dropout = float(cfg.get("dropout", 0.1))

    model = MLP(
        in_dim=EMG_DIM,
        num_classes=len(labels),
        hidden_sizes=list(hidden_sizes),
        dropout=dropout,
    ).to(device)

    model.load_state_dict(ckpt["model_state"])
    model.eval()

    # Normalization stats
    norm = ckpt.get("norm_stats", None)
    if norm is None:
        raise ValueError("Checkpoint missing 'norm_stats'.")

    emg_mean = np.array(norm["emg_mean"], dtype=np.float32)
    emg_std = np.array(norm["emg_std"], dtype=np.float32)

    meta = {
        "cfg": cfg,
        "labels": labels,
        "emg_mean": emg_mean,
        "emg_std": emg_std,
    }
    return model, meta


class LiveClassifier:
    def __init__(
        self,
        model: MLP,
        labels: list[str],
        emg_mean: np.ndarray,
        emg_std: np.ndarray,
        window_size: int = 1,
        window_reduce: str = "mean",
        device: torch.device = torch.device("cpu"),
        print_hz: float = 20.0,
        smooth_pred: int = 1,  # majority vote over last N predictions
    ):
        self.model = model
        self.labels = labels
        self.emg_mean = emg_mean
        self.emg_std = emg_std
        self.window_size = int(window_size)
        self.window_reduce = window_reduce
        self.device = device

        self.frames: Deque[np.ndarray] = deque(maxlen=self.window_size)
        self.last_print_time = 0.0
        self.print_period = 1.0 / max(print_hz, 1e-6)

        self.pred_hist: Deque[int] = deque(maxlen=max(1, smooth_pred))

    def add_frame(self, emg: np.ndarray):
        # emg: (8,)
        self.frames.append(emg)

    def _make_feature(self) -> Optional[np.ndarray]:
        if len(self.frames) < self.window_size:
            return None

        w = np.stack(self.frames, axis=0)  # (W, 8)
        if self.window_reduce == "mean":
            x = w.mean(axis=0)
        elif self.window_reduce == "last":
            x = w[-1]
        else:
            raise ValueError(f"Unknown window_reduce: {self.window_reduce}")

        # Normalize
        x = (x - self.emg_mean) / self.emg_std
        return x.astype(np.float32)

    @torch.no_grad()
    def step_and_maybe_print(self):
        now = time.time()
        if now - self.last_print_time < self.print_period:
            return

        x = self._make_feature()
        if x is None:
            _print_overwrite(f"Buffering... ({len(self.frames)}/{self.window_size})")
            self.last_print_time = now
            return

        xt = torch.from_numpy(x).to(self.device).unsqueeze(0)  # (1, 8)
        logits = self.model(xt)
        probs = torch.softmax(logits, dim=-1).squeeze(0).detach().cpu().numpy()  # (C,)
        pred = int(probs.argmax())

        self.pred_hist.append(pred)
        if len(self.pred_hist) == self.pred_hist.maxlen:
            # majority vote smoothing
            pred = int(np.bincount(np.array(self.pred_hist)).argmax())

        pred_label = self.labels[pred]
        topk = probs.argsort()[::-1][:3]
        top_str = " | ".join([f"{self.labels[i]} {probs[i] * 100:5.1f}%" for i in topk])

        _print_overwrite(f"Pred: {pred_label:<8}   {top_str}")
        self.last_print_time = now


def main():
    parser = argparse.ArgumentParser(description="Live Myo EMG classification")
    parser.add_argument(
        "--ckpt", type=str, required=True, help="Path to checkpoint (best.pt/last.pt)"
    )
    parser.add_argument(
        "--device", type=str, default=None, help='e.g. "cuda", "cpu", "cuda:0"'
    )
    parser.add_argument(
        "--mode", type=str, default="emg", help='Myo mode, usually "emg"'
    )
    parser.add_argument(
        "--print_hz",
        type=float,
        default=20.0,
        help="How often to update terminal output",
    )
    parser.add_argument(
        "--smooth_pred",
        type=int,
        default=1,
        help="Majority vote over last N predictions",
    )
    args = parser.parse_args()

    device = (
        torch.device(args.device)
        if args.device
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )

    model, meta = load_checkpoint(args.ckpt, device=device)
    cfg = meta["cfg"]
    labels = list(meta["labels"])
    emg_mean = meta["emg_mean"]
    emg_std = meta["emg_std"]

    window_size = int(cfg.get("window_size", 1))
    window_reduce = cfg.get("window_reduce", "mean")

    live = LiveClassifier(
        model=model,
        labels=labels,
        emg_mean=emg_mean,
        emg_std=emg_std,
        window_size=window_size,
        window_reduce=window_reduce,
        device=device,
        print_hz=float(args.print_hz),
        smooth_pred=max(1, int(args.smooth_pred)),
    )

    # ----------------- Myo setup -----------------
    m = Myo(mode=emg_mode.PREPROCESSED)
    m.connect()

    def on_emg(emg, movement):
        arr = np.asarray(list(emg), dtype=np.float32)
        if arr.shape[0] != EMG_DIM:
            return
        live.add_frame(arr)
        live.step_and_maybe_print()

    def on_battery(bat):
        # Print battery once without clutter
        sys.stdout.write("\n")
        print("Battery level:", bat)

    m.add_emg_handler(on_emg)
    m.add_battery_handler(on_battery)

    m.set_leds([0, 128, 0], [0, 128, 0])
    m.vibrate(1)

    print(f"Loaded ckpt: {args.ckpt}")
    print(
        f"Device: {device} | window_size={window_size} | window_reduce={window_reduce} | classes={labels}"
    )
    print("Press Ctrl+C to stop.\n")

    # Main loop
    try:
        while True:
            m.run()
    except KeyboardInterrupt:
        sys.stdout.write("\n")
        print("Stopping.")


if __name__ == "__main__":
    main()
