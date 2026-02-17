#!/usr/bin/env python3
"""
live_classify_vector8.py

Live inference from Myo RAW (200Hz) + UnetEncoder checkpoint, with an
8-direction "vector" interpretation for N/NE/E/SE/S/SW/W/NW.

Key idea:
- Keep your original 6-way model softmax for base classes.
- Build a 2D direction vector from directional logits:
      x = logit(E) - logit(W)
      y = logit(N) - logit(S)
- Score 8 compass directions by dot(u_k, v) and softmax over those 8 scores.

This enables diagonals (NE/NW/SE/SW) when both axes are strong.

Run:
  uv run scripts/live_classify_vector8.py --ckpt good_runs/noble-sweep-21/BEST_acc99.pt
"""

from __future__ import annotations

import argparse
import math
import time
from collections import deque
from pathlib import Path
from typing import Deque, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from gripvector import UnetEncoder, Myo, emg_mode, LABELS

LABELS = sorted(LABELS)  # matches your fixed class ordering

def angle_strength_from_xy(x: float, y: float) -> tuple[float, float]:
    """
    Returns (angle_rad, strength).
    angle_rad: atan2(y, x), where +x=E, +y=N
    """
    ang = math.atan2(y, x)
    strength = math.sqrt(x * x + y * y)
    return ang, strength


def draw_ascii_compass(angle_rad: float, strength: float, radius: int = 9) -> str:
    """
    Draw a simple compass with an arrow.
    radius controls size (odd-ish recommended).
    strength controls arrow length (clamped).
    """
    # grid size
    size = radius * 2 + 1
    cx = cy = radius

    # clamp length into [0, radius]
    # You can tune this scaling based on observed ||v||
    # Here we squash using tanh so it saturates nicely.
    L = int(round(radius * math.tanh(strength / 4.0)))

    # endpoint of arrow in grid coordinates
    # note: y axis in terminal grows downward, so subtract for "up"
    ex = cx + int(round(L * math.cos(angle_rad)))
    ey = cy - int(round(L * math.sin(angle_rad)))

    # initialize canvas
    grid = [[" " for _ in range(size)] for _ in range(size)]

    # draw circle outline (rough)
    for yy in range(size):
        for xx in range(size):
            dx = xx - cx
            dy = yy - cy
            d = math.sqrt(dx * dx + dy * dy)
            if abs(d - radius) < 0.6:
                grid[yy][xx] = "·"

    # cardinal labels
    if cy - radius >= 0: grid[cy - radius][cx] = "N"
    if cy + radius < size: grid[cy + radius][cx] = "S"
    if cx + radius < size: grid[cy][cx + radius] = "E"
    if cx - radius >= 0: grid[cy][cx - radius] = "W"

    # center
    grid[cy][cx] = "⊕"

    # draw arrow line (Bresenham-like simple)
    steps = max(abs(ex - cx), abs(ey - cy), 1)
    for i in range(1, steps + 1):
        xx = cx + int(round((ex - cx) * i / steps))
        yy = cy + int(round((ey - cy) * i / steps))
        if 0 <= xx < size and 0 <= yy < size:
            grid[yy][xx] = "█"

    # arrowhead
    if 0 <= ex < size and 0 <= ey < size:
        grid[ey][ex] = "▲"

    return "\n".join("".join(row) for row in grid)

# ----------------------------
# Streaming preprocessing
# ----------------------------

class StreamingEnvelope:
    """
    Streaming envelope:
      RAW int8 -> float -> abs -> EMA low-pass
    Produces one envelope sample (C,) per raw sample (C,).
    """

    def __init__(self, fs_hz: float, cutoff_hz: float, num_channels: int = 8):
        if cutoff_hz <= 0:
            raise ValueError("cutoff_hz must be > 0")
        self.fs_hz = float(fs_hz)
        self.cutoff_hz = float(cutoff_hz)
        self.num_channels = int(num_channels)

        dt = 1.0 / self.fs_hz
        rc = 1.0 / (2.0 * math.pi * self.cutoff_hz)
        self.alpha = dt / (rc + dt)

        self._y = np.zeros((self.num_channels,), dtype=np.float32)
        self._initialized = False

    def step(self, emg_int8: np.ndarray) -> np.ndarray:
        x = emg_int8.astype(np.float32) / 128.0
        x = np.abs(x)

        if not self._initialized:
            self._y = x.astype(np.float32)
            self._initialized = True
        else:
            self._y = self._y + self.alpha * (x - self._y)

        return self._y.copy()


def zscore_window(x_ct: np.ndarray, mean_c: np.ndarray, std_c: np.ndarray) -> np.ndarray:
    # x_ct: (C, T), mean/std: (C,)
    return ((x_ct - mean_c[:, None]) / std_c[:, None]).astype(np.float32)


def render_probs(labels: List[str], probs: np.ndarray, width: int = 30) -> str:
    lines: List[str] = []
    order = np.argsort(-probs)
    for i in order:
        p = float(probs[i])
        bar_n = int(round(p * width))
        bar = "█" * bar_n + " " * (width - bar_n)
        lines.append(f"{labels[i]:>10s} | {bar} | {p * 100:5.1f}%")
    return "\n".join(lines)


# ----------------------------
# Checkpoint helpers
# ----------------------------

def _get_cfg_val(cfg: dict, key: str, default=None):
    return cfg.get(key, default)


def load_model_from_checkpoint(
    ckpt_path: str | Path, device: torch.device
) -> tuple[nn.Module, dict, dict]:
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)

    model_cfg = ckpt.get("model_config")
    if model_cfg is None:
        raise ValueError("Checkpoint missing 'model_config'")

    norm_stats = ckpt.get("norm_stats")
    if norm_stats is None or "mean" not in norm_stats or "std" not in norm_stats:
        raise ValueError("Checkpoint missing 'norm_stats' with 'mean' and 'std'")

    try:
        model = UnetEncoder(**model_cfg)
    except TypeError:
        from gripvector import UnetEncoderConfig
        cfg_obj = UnetEncoderConfig(**model_cfg)
        model = UnetEncoder(cfg_obj)

    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()

    return model, model_cfg, norm_stats


# ----------------------------
# Vector-8 directional postprocess
# ----------------------------

DIR8_LABELS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max()
    ex = np.exp(x)
    return ex / (ex.sum() + 1e-12)


def dir8_probs_from_direction_logits(
    lN: float,
    lS: float,
    lE: float,
    lW: float,
    temp: float = 1.0,
) -> tuple[np.ndarray, float, float, float]:
    """
    Build an 8-way direction distribution from the 4 directional logits using the vector method.

    v = (x, y) where:
      x = lE - lW
      y = lN - lS

    Scores for each compass direction are dot(u_k, v) / temp,
    then softmax over 8.

    Returns:
      probs8: (8,)
      strength: ||v||
      x, y: components
    """
    x = float(lE - lW)
    y = float(lN - lS)
    v = np.array([x, y], dtype=np.float32)
    strength = float(np.linalg.norm(v))

    # unit vectors for [N, NE, E, SE, S, SW, W, NW]
    u = np.array(
        [
            [0.0, 1.0],   # N
            [1.0, 1.0],   # NE
            [1.0, 0.0],   # E
            [1.0, -1.0],  # SE
            [0.0, -1.0],  # S
            [-1.0, -1.0], # SW
            [-1.0, 0.0],  # W
            [-1.0, 1.0],  # NW
        ],
        dtype=np.float32,
    )
    u = u / np.linalg.norm(u, axis=1, keepdims=True)

    # If no direction preference, return uniform
    if strength < 1e-6:
        return np.ones((8,), dtype=np.float32) / 8.0, 0.0, x, y

    scores = (u @ v) / max(1e-6, float(temp))
    probs8 = _softmax(scores).astype(np.float32)
    return probs8, strength, x, y


def build_direction_indices(labels: List[str]) -> dict[str, int]:
    """
    Returns indices for {"north","south","east","west"} inside labels.
    Raises if any are missing.
    """
    wanted = ["north", "south", "east", "west"]
    idx = {}
    for w in wanted:
        if w not in labels:
            raise ValueError(f"Label '{w}' not in labels list: {labels}")
        idx[w] = labels.index(w)
    return idx


# ----------------------------
# Live inference runner
# ----------------------------

class LiveMyoInferVector8:
    def __init__(
        self,
        ckpt_path: str | Path,
        device: str = "cuda",
        print_hz: float = 10.0,
        serial_timeout_s: float = 0.1,
        # optional overrides (normally None: read from checkpoint config)
        override_window_s: Optional[float] = None,
        override_step_s: Optional[float] = None,
        override_fs_hz: Optional[float] = None,
        override_cutoff_hz: Optional[float] = None,
        labels: List[str] = LABELS,
        # vector-8 behavior
        dir_temp: float = 1.0,
        dir_gate: float = 0.60,  # require directional mass >= this to show dir8 strongly
    ):
        self.labels = labels
        self.device = torch.device(device)
        self.print_hz = float(print_hz)
        self.serial_timeout_s = float(serial_timeout_s)

        self.dir_temp = float(dir_temp)
        self.dir_gate = float(dir_gate)

        self.dir_idx = build_direction_indices(self.labels)

        self.model, self.model_cfg, norm_stats = load_model_from_checkpoint(ckpt_path, self.device)

        cfg_window = float(_get_cfg_val(self.model_cfg, "window_duration_s", 0.25))
        cfg_step = float(_get_cfg_val(self.model_cfg, "step_duration_s", 0.10))
        cfg_fs = float(_get_cfg_val(self.model_cfg, "sampling_rate", 200.0))

        self.window_s = float(override_window_s) if override_window_s is not None else cfg_window
        self.step_s = float(override_step_s) if override_step_s is not None else cfg_step
        self.fs_hz = float(override_fs_hz) if override_fs_hz is not None else cfg_fs

        if abs(self.fs_hz - 200.0) > 1e-3:
            print(
                f"[warn] sampling_rate in checkpoint/config is {self.fs_hz}, "
                f"but Myo RAW mode is 200Hz. Consider fixing config/checkpoint.",
                flush=True,
            )

        cfg_cutoff = _get_cfg_val(self.model_cfg, "envelope_cutoff_hz", 4.0)
        self.cutoff_hz = float(override_cutoff_hz) if override_cutoff_hz is not None else float(cfg_cutoff)

        self.Tw = int(round(self.window_s * self.fs_hz))
        self.hop = int(round(self.step_s * self.fs_hz))
        if self.Tw <= 0:
            raise ValueError(f"window_duration_s too small -> Tw={self.Tw}")
        if self.hop <= 0:
            raise ValueError(f"step_duration_s too small -> hop={self.hop}")

        mean = np.asarray(norm_stats["mean"], dtype=np.float32)
        std = np.asarray(norm_stats["std"], dtype=np.float32)
        if mean.shape != (8,) or std.shape != (8,):
            raise ValueError(f"Expected norm_stats mean/std shape (8,), got {mean.shape} / {std.shape}")
        self.mean_c = mean
        self.std_c = np.maximum(std, 1e-6)

        self.myo = Myo(mode=emg_mode.RAW)
        self.env = StreamingEnvelope(fs_hz=self.fs_hz, cutoff_hz=self.cutoff_hz, num_channels=8)

        self.buf: Deque[np.ndarray] = deque(maxlen=self.Tw)
        self._samples_since_infer = 0
        self._last_print_t = 0.0

        self.last_probs6 = np.ones((len(labels),), dtype=np.float32) / len(labels)
        self.last_probs8 = np.ones((8,), dtype=np.float32) / 8.0
        self.last_strength = 0.0
        self.last_xy = (0.0, 0.0)

    def connect(self) -> None:
        self.myo.add_emg_handler(self._on_emg)
        self.myo.connect()

        try:
            self.myo.bt.ser.timeout = self.serial_timeout_s
        except Exception as e:
            print("Warning: could not set serial timeout:", e, flush=True)

        try:
            self.myo.sleep_mode(1)
            self.myo.set_leds([0, 128, 255], [0, 128, 255])
            self.myo.vibrate(1)
        except Exception:
            pass

        print(
            f"Connected. Using config from checkpoint:\n"
            f"  window_duration_s={self.window_s:.3f} (Tw={self.Tw} samples)\n"
            f"  step_duration_s  ={self.step_s:.3f} (hop={self.hop} samples)\n"
            f"  sampling_rate    ={self.fs_hz:.1f} Hz\n"
            f"  envelope_cutoff  ={self.cutoff_hz:.2f} Hz\n"
            f"Vector-8:\n"
            f"  dir_temp         ={self.dir_temp:.2f}\n"
            f"  dir_gate         ={self.dir_gate:.2f}\n",
            flush=True,
        )

    def _on_emg(self, emg, moving=0) -> None:
        if emg is None or len(emg) != 8:
            return

        emg_np = np.asarray(emg, dtype=np.int8)
        env_sample = self.env.step(emg_np)
        self.buf.append(env_sample)

        self._samples_since_infer += 1
        if len(self.buf) < self.Tw:
            return
        if self._samples_since_infer < self.hop:
            return

        self._samples_since_infer = 0
        self._infer_once()

    @torch.no_grad()
    def _infer_once(self) -> None:
        x_tc = np.stack(list(self.buf), axis=0).astype(np.float32)  # (Tw, 8)
        x_ct = np.transpose(x_tc, (1, 0))                           # (8, Tw)
        x_ct = zscore_window(x_ct, self.mean_c, self.std_c)         # (8, Tw)

        x = torch.from_numpy(x_ct[None, ...]).to(self.device)       # (1, 8, Tw)
        logits_t = self.model(x)                                    # (1, K)
        logits = logits_t[0].detach().cpu().numpy().astype(np.float32)  # (K,)

        # Base 6-way probs
        probs6 = torch.softmax(logits_t, dim=1)[0].detach().cpu().numpy().astype(np.float32)
        self.last_probs6 = probs6

        # Vector-8 from directional logits (NOT probs)
        lN = float(logits[self.dir_idx["north"]])
        lS = float(logits[self.dir_idx["south"]])
        lE = float(logits[self.dir_idx["east"]])
        lW = float(logits[self.dir_idx["west"]])

        probs8, strength, xcomp, ycomp = dir8_probs_from_direction_logits(
            lN=lN, lS=lS, lE=lE, lW=lW, temp=self.dir_temp
        )
        self.last_probs8 = probs8
        self.last_strength = strength
        self.last_xy = (xcomp, ycomp)

        now = time.time()
        if now - self._last_print_t >= (1.0 / max(1e-6, self.print_hz)):
            self._last_print_t = now
            self._print_status()

    def _print_status(self) -> None:
        # Directional gating using 6-way probs: only show dir8 confidently if model believes it's directional
        pN = float(self.last_probs6[self.dir_idx["north"]])
        pS = float(self.last_probs6[self.dir_idx["south"]])
        pE = float(self.last_probs6[self.dir_idx["east"]])
        pW = float(self.last_probs6[self.dir_idx["west"]])
        p_dir = pN + pS + pE + pW

        top6 = int(np.argmax(self.last_probs6))
        top6_label = self.labels[top6]
        top6_p = float(self.last_probs6[top6])

        top8 = int(np.argmax(self.last_probs8))
        top8_label = DIR8_LABELS[top8]
        top8_p = float(self.last_probs8[top8])

        xcomp, ycomp = self.last_xy

        ang, strength = angle_strength_from_xy(xcomp, ycomp)
        compass = draw_ascii_compass(ang, strength, radius=9)


        print("\033[2J\033[H", end="")  # clear + home
        print("Live EMG Inference (Myo RAW 200Hz) — Vector-8 Directions")
        print(
            f"ckpt cfg: window={self.window_s:.3f}s, step={self.step_s:.3f}s, fs={self.fs_hz:.1f}Hz, cutoff={self.cutoff_hz:.2f}Hz"
        )
        print(f"device={self.device} | update={self.print_hz:.1f} Hz")
        print("-" * 60)
        print(f"6-way pred: {top6_label.upper():<10s} ({top6_p * 100:5.1f}%)")
        print(f"dir mass (N+S+E+W): {p_dir * 100:5.1f}% | v=(x={xcomp:+.2f}, y={ycomp:+.2f}) | ||v||={self.last_strength:.2f}")
        print("-" * 60)

        print(compass)
        print("-" * 60)

        print("6-way probs:")
        print(render_probs(self.labels, self.last_probs6, width=30))
        print("-" * 60)

        if p_dir >= self.dir_gate:
            print(f"8-way direction (enabled): top={top8_label} ({top8_p*100:5.1f}%)  temp={self.dir_temp:.2f}")
            print(render_probs(DIR8_LABELS, self.last_probs8, width=30))
        else:
            print(f"8-way direction (gated off, dir_mass<{self.dir_gate:.2f}).")
            print("Tip: lower --dir_gate to see directions more often.")

        print("\nCtrl+C to exit.", flush=True)

    def run_forever(self) -> None:
        try:
            while True:
                self.myo.run()
                time.sleep(0.001)
        except KeyboardInterrupt:
            pass
        finally:
            try:
                self.myo.disconnect()
            except Exception:
                pass


# ----------------------------
# CLI
# ----------------------------

def main():
    p = argparse.ArgumentParser(
        description="Live Myo RAW inference using checkpoint config + Vector-8 directional postprocess."
    )
    p.add_argument("--ckpt", type=str, required=True, help="Path to .pt checkpoint.")
    p.add_argument("--device", type=str, default="cuda", help="cuda | cpu | cuda:0 etc.")
    p.add_argument("--print_hz", type=float, default=10.0, help="UI refresh rate (Hz).")
    p.add_argument("--timeout", type=float, default=0.1, help="Serial read timeout (seconds).")

    # Optional overrides
    p.add_argument("--window", type=float, default=None, help="Override window_duration_s (seconds).")
    p.add_argument("--step", type=float, default=None, help="Override step_duration_s (seconds).")
    p.add_argument("--fs", type=float, default=None, help="Override sampling_rate (Hz).")
    p.add_argument("--cutoff", type=float, default=None, help="Override envelope cutoff (Hz).")

    # Vector-8 knobs
    p.add_argument("--dir_temp", type=float, default=1.0, help="Softmax temperature for 8-way direction (lower=sharper).")
    p.add_argument("--dir_gate", type=float, default=0.60, help="Only show 8-way direction if (pN+pS+pE+pW) >= this.")

    args = p.parse_args()

    runner = LiveMyoInferVector8(
        ckpt_path=args.ckpt,
        device=args.device,
        print_hz=args.print_hz,
        serial_timeout_s=args.timeout,
        override_window_s=args.window,
        override_step_s=args.step,
        override_fs_hz=args.fs,
        override_cutoff_hz=args.cutoff,
        dir_temp=args.dir_temp,
        dir_gate=args.dir_gate,
    )

    print("Connecting Myo (RAW)...", flush=True)
    runner.connect()
    runner.run_forever()


if __name__ == "__main__":
    main()

