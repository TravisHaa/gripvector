from __future__ import annotations

import argparse
import math
import time
from collections import deque
from pathlib import Path
from typing import Deque, List, Optional

import numpy as np
import torch
import torch.nn as nn

from gripvector import UnetEncoder, Myo, emg_mode, LABELS

LABELS = sorted(LABELS)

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


def zscore_window(
    x_ct: np.ndarray, mean_c: np.ndarray, std_c: np.ndarray
) -> np.ndarray:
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
    if key in cfg:
        return cfg[key]
    # tolerate alternate naming if you ever rename fields
    return default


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

    # Build model: handle either UnetEncoder(cfg_dataclass) or UnetEncoder(**kwargs)
    try:
        model = UnetEncoder(**model_cfg)
    except TypeError:
        from gripvector import UnetEncoderConfig  # adjust if needed

        cfg_obj = UnetEncoderConfig(**model_cfg)
        model = UnetEncoder(cfg_obj)

    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()

    return model, model_cfg, norm_stats

# ----------------------------
# Live inference runner
# ----------------------------

class LiveMyoInfer:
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
    ):
        self.labels = labels
        self.device = torch.device(device)
        self.print_hz = float(print_hz)
        self.serial_timeout_s = float(serial_timeout_s)

        self.model, self.model_cfg, norm_stats = load_model_from_checkpoint(
            ckpt_path, self.device
        )

        # ---- Get timing params FROM CHECKPOINT CONFIG (with optional overrides) ----
        cfg_window = float(_get_cfg_val(self.model_cfg, "window_duration_s", 0.25))
        cfg_step = float(_get_cfg_val(self.model_cfg, "step_duration_s", 0.10))
        cfg_fs = float(_get_cfg_val(self.model_cfg, "sampling_rate", 200.0))

        self.window_s = (
            float(override_window_s) if override_window_s is not None else cfg_window
        )
        self.step_s = (
            float(override_step_s) if override_step_s is not None else cfg_step
        )
        self.fs_hz = float(override_fs_hz) if override_fs_hz is not None else cfg_fs

        # In RAW mode, fs should be 200Hz. Warn if mismatch (but still run).
        if abs(self.fs_hz - 200.0) > 1e-3:
            print(
                f"[warn] sampling_rate in checkpoint/config is {self.fs_hz}, "
                f"but Myo RAW mode is 200Hz. Consider fixing config/checkpoint.",
                flush=True,
            )

        # Envelope cutoff: if you later store it in config, we’ll use it; else default to 4 Hz.
        cfg_cutoff = _get_cfg_val(self.model_cfg, "envelope_cutoff_hz", None)
        if cfg_cutoff is None:
            cfg_cutoff = 4.0
        self.cutoff_hz = (
            float(override_cutoff_hz)
            if override_cutoff_hz is not None
            else float(cfg_cutoff)
        )

        # Convert durations -> samples
        self.Tw = int(round(self.window_s * self.fs_hz))
        self.hop = int(round(self.step_s * self.fs_hz))
        if self.Tw <= 0:
            raise ValueError(f"window_duration_s too small -> Tw={self.Tw}")
        if self.hop <= 0:
            raise ValueError(f"step_duration_s too small -> hop={self.hop}")

        # norm stats
        mean = np.asarray(norm_stats["mean"], dtype=np.float32)
        std = np.asarray(norm_stats["std"], dtype=np.float32)
        if mean.shape != (8,) or std.shape != (8,):
            raise ValueError(
                f"Expected norm_stats mean/std shape (8,), got {mean.shape} / {std.shape}"
            )
        self.mean_c = mean
        self.std_c = np.maximum(std, 1e-6)

        # Myo + streaming envelope
        self.myo = Myo(mode=emg_mode.RAW)
        self.env = StreamingEnvelope(
            fs_hz=self.fs_hz, cutoff_hz=self.cutoff_hz, num_channels=8
        )

        # Buffer of envelope samples (each is (8,))
        self.buf: Deque[np.ndarray] = deque(maxlen=self.Tw)
        self._samples_since_infer = 0
        self._last_print_t = 0.0

        self.last_probs = np.ones((len(labels),), dtype=np.float32) / len(labels)

    def connect(self) -> None:
        self.myo.add_emg_handler(self._on_emg)
        self.myo.connect()

        # Prevent blocking forever (same fix as your recorder)
        try:
            self.myo.bt.ser.timeout = self.serial_timeout_s
        except Exception as e:
            print("Warning: could not set serial timeout:", e, flush=True)

        # keep awake + feedback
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
            f"  envelope_cutoff  ={self.cutoff_hz:.2f} Hz\n",
            flush=True,
        )

    def _on_emg(self, emg, moving=0) -> None:
        if emg is None or len(emg) != 8:
            return

        emg_np = np.asarray(emg, dtype=np.int8)  # (8,)
        env_sample = self.env.step(emg_np)  # (8,)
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
        x_ct = np.transpose(x_tc, (1, 0))  # (8, Tw)

        x_ct = zscore_window(x_ct, self.mean_c, self.std_c)  # (8, Tw)

        x = torch.from_numpy(x_ct[None, ...]).to(self.device)  # (1, 8, Tw)
        logits = self.model(x)  # (1, num_classes)
        probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
        self.last_probs = probs.astype(np.float32)

        now = time.time()
        if now - self._last_print_t >= (1.0 / max(1e-6, self.print_hz)):
            self._last_print_t = now
            self._print_status()

    def _print_status(self) -> None:
        top = int(np.argmax(self.last_probs))
        top_label = self.labels[top]
        top_p = float(self.last_probs[top])

        print("\033[2J\033[H", end="")  # clear screen + home
        print("Live EMG Inference (Myo RAW 200Hz)")
        print(
            f"ckpt cfg: window={self.window_s:.3f}s, step={self.step_s:.3f}s, fs={self.fs_hz:.1f}Hz, cutoff={self.cutoff_hz:.2f}Hz"
        )
        print(f"device={self.device} | update={self.print_hz:.1f} Hz")
        print("-" * 60)
        print(f"Pred: {top_label.upper():<10s} ({top_p * 100:5.1f}%)")
        print("-" * 60)
        print(render_probs(self.labels, self.last_probs, width=30))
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
        description="Live Myo RAW inference using params from the checkpoint config."
    )
    p.add_argument("--ckpt", type=str, required=True, help="Path to .pt checkpoint.")
    p.add_argument(
        "--device", type=str, default="cuda", help="cuda | cpu | cuda:0 etc."
    )
    p.add_argument(
        "--print_hz",
        type=float,
        default=10.0,
        help="How often to update the screen (Hz).",
    )
    p.add_argument(
        "--timeout", type=float, default=0.1, help="Serial read timeout (seconds)."
    )

    # Optional overrides (normally you don’t use these)
    p.add_argument(
        "--window",
        type=float,
        default=None,
        help="Override window_duration_s (seconds).",
    )
    p.add_argument(
        "--step", type=float, default=None, help="Override step_duration_s (seconds)."
    )
    p.add_argument(
        "--fs", type=float, default=None, help="Override sampling_rate (Hz)."
    )
    p.add_argument(
        "--cutoff", type=float, default=None, help="Override envelope cutoff (Hz)."
    )

    args = p.parse_args()

    runner = LiveMyoInfer(
        ckpt_path=args.ckpt,
        device=args.device,
        print_hz=args.print_hz,
        serial_timeout_s=args.timeout,
        override_window_s=args.window,
        override_step_s=args.step,
        override_fs_hz=args.fs,
        override_cutoff_hz=args.cutoff,
    )

    print("Connecting Myo (RAW)...", flush=True)
    runner.connect()
    runner.run_forever()

if __name__ == "__main__":
    main()
