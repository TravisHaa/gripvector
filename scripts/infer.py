"""
compass.py

Live inference from Myo RAW (200hz) with 8-direction "vector" interpretation
+ aggregation:
  - running mode over last N argmax labels (6-way)
  - running mean over last N directional logits (N,S,E,W) for 8-way compass
"""

import argparse
import math
import time
from collections import Counter, deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from gripvector import UnetEncoder, Myo, emg_mode, LABELS, COMPASS

LABELS = sorted(LABELS)
DIR8 = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]

# Desired fixed display order
DISPLAY_ORDER6 = ["neutral", "north", "south", "east", "west", "fist"]


# ----------------------------
# Streaming preprocessing
# ----------------------------

class StreamingEnvelope:
    """RAW int8 -> float -> abs -> EMA low-pass"""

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
    return ((x_ct - mean_c[:, None]) / std_c[:, None]).astype(np.float32)


def render_probs_in_order(label_order: list[str], probs_by_label: dict[str, float], width: int = 30) -> str:
    lines: list[str] = []
    for lab in label_order:
        p = float(probs_by_label.get(lab, 0.0))
        bar_n = int(round(p * width))
        bar = "█" * bar_n + " " * (width - bar_n)
        lines.append(f"{lab:>10s} | {bar} | {p * 100:5.1f}%")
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
        if "global" in norm_stats.keys():
            norm_stats = norm_stats["global"]
        else:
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


def direction_indices(labels: list[str]) -> dict[str, int]:
    need = ["north", "south", "east", "west", "neutral", "fist"]
    out: dict[str, int] = {}
    for k in need:
        if k not in labels:
            raise ValueError(f"Label '{k}' not in labels list: {labels}")
        out[k] = labels.index(k)
    return out


# ----------------------------
# Vector -> best of 8 compass directions
# ----------------------------

def pick_dir8_from_logits(lN: float, lS: float, lE: float, lW: float, temp: float = 1.0) -> str:
    x = float(lE - lW)
    y = float(lN - lS)
    v = np.array([x, y], dtype=np.float32)

    if float(np.linalg.norm(v)) < 1e-6:
        return "N"

    u = np.array(
        [
            [0.0, 1.0],    # N
            [1.0, 1.0],    # NE
            [1.0, 0.0],    # E
            [1.0, -1.0],   # SE
            [0.0, -1.0],   # S
            [-1.0, -1.0],  # SW
            [-1.0, 0.0],   # W
            [-1.0, 1.0],   # NW
        ],
        dtype=np.float32,
    )
    u = u / np.linalg.norm(u, axis=1, keepdims=True)

    scores = (u @ v) / max(1e-6, float(temp))
    k = int(np.argmax(scores))
    return DIR8[k]


# ----------------------------
# Live runner
# ----------------------------

class LiveMyoCompass:
    def __init__(
        self,
        ckpt_path: str | Path,
        device: str = "cuda",
        print_hz: float = 10.0,
        serial_timeout_s: float = 0.1,
        override_window_s: float | None = None,
        override_step_s: float | None = None,
        override_fs_hz: float | None = None,
        override_cutoff_hz: float | None = None,
        labels: list[str] = LABELS,
        dir_temp: float = 1.0,
        aggregate_n: int = 1,
    ):
        self.labels = labels
        self.dir_temp = float(dir_temp)
        self.aggregate_n = max(1, int(aggregate_n))

        self.device = torch.device(device)
        self.print_hz = float(print_hz)
        self.serial_timeout_s = float(serial_timeout_s)

        self.idx = direction_indices(self.labels)

        self.model, self.model_cfg, norm_stats = load_model_from_checkpoint(ckpt_path, self.device)

        cfg_window = float(_get_cfg_val(self.model_cfg, "window_duration_s", 0.25))
        cfg_step = float(_get_cfg_val(self.model_cfg, "step_duration_s", 0.10))
        cfg_fs = float(_get_cfg_val(self.model_cfg, "sampling_rate", 200.0))
        cfg_cutoff = float(_get_cfg_val(self.model_cfg, "envelope_cutoff_hz", 4.0))

        self.window_s = float(override_window_s) if override_window_s is not None else cfg_window
        self.step_s = float(override_step_s) if override_step_s is not None else cfg_step
        self.fs_hz = float(override_fs_hz) if override_fs_hz is not None else cfg_fs
        self.cutoff_hz = float(override_cutoff_hz) if override_cutoff_hz is not None else cfg_cutoff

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

        self.buf: deque[np.ndarray] = deque(maxlen=self.Tw)
        self._samples_since_infer = 0
        self._last_print_t = 0.0

        # latest instantaneous 6-way probs (for bars)
        self.last_probs6 = np.ones((len(self.labels),), dtype=np.float32) / len(self.labels)

        # Aggregation buffers
        self._pred_hist: deque[str] = deque(maxlen=self.aggregate_n)
        self._dir_logits_hist: deque[np.ndarray] = deque(maxlen=self.aggregate_n)  # each is (4,) [N,S,E,W]

        # What we display
        self.last_top_label_inst = "unknown"
        self.last_top_label_mode = "unknown"
        self.last_compass_key = "FULL"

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
            f"Connected.\n"
            f"  window_duration_s={self.window_s:.3f} (Tw={self.Tw})\n"
            f"  step_duration_s  ={self.step_s:.3f} (hop={self.hop})\n"
            f"  sampling_rate    ={self.fs_hz:.1f} Hz\n"
            f"  envelope_cutoff  ={self.cutoff_hz:.2f} Hz\n"
            f"  dir_temp         ={self.dir_temp:.2f}\n"
            f"  aggregate_n      ={self.aggregate_n}\n",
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

    @staticmethod
    def _mode_label(seq: list[str]) -> str:
        # Counter.most_common tie-breaks stably by first-seen order.
        return Counter(seq).most_common(1)[0][0]

    @staticmethod
    def _mean_dir_logits(hist: deque[np.ndarray]) -> np.ndarray:
        # hist contains (4,) arrays [N,S,E,W]
        if len(hist) == 0:
            return np.zeros((4,), dtype=np.float32)
        return np.mean(np.stack(list(hist), axis=0), axis=0).astype(np.float32)

    @torch.no_grad()
    def _infer_once(self) -> None:
        x_tc = np.stack(list(self.buf), axis=0).astype(np.float32)  # (Tw, 8)
        x_ct = np.transpose(x_tc, (1, 0))                           # (8, Tw)
        x_ct = zscore_window(x_ct, self.mean_c, self.std_c)         # (8, Tw)

        x = torch.from_numpy(x_ct[None, ...]).to(self.device)       # (1, 8, Tw)
        logits_t = self.model(x)                                    # (1, K)
        logits = logits_t[0].detach().cpu().numpy().astype(np.float32)

        probs6 = torch.softmax(logits_t, dim=1)[0].detach().cpu().numpy().astype(np.float32)
        self.last_probs6 = probs6

        # instantaneous top label (argmax of probs)
        top_inst = int(np.argmax(probs6))
        top_inst_label = self.labels[top_inst]
        self.last_top_label_inst = top_inst_label

        # update label history + mode label
        self._pred_hist.append(top_inst_label)
        top_mode_label = self._mode_label(list(self._pred_hist))
        self.last_top_label_mode = top_mode_label

        # update directional-logit history (use RAW logits, not probs)
        lN = float(logits[self.idx["north"]])
        lS = float(logits[self.idx["south"]])
        lE = float(logits[self.idx["east"]])
        lW = float(logits[self.idx["west"]])
        self._dir_logits_hist.append(np.array([lN, lS, lE, lW], dtype=np.float32))

        # aggregated directional logits -> 8-way compass
        lN_m, lS_m, lE_m, lW_m = self._mean_dir_logits(self._dir_logits_hist).tolist()
        dir8_key = pick_dir8_from_logits(lN_m, lS_m, lE_m, lW_m, temp=self.dir_temp)

        # Choose compass glyph based on aggregated (mode) label,
        # but if it's directional, use the aggregated dir8 direction.
        if top_mode_label == "neutral":
            compass_key = "NEUTRAL"
        elif top_mode_label == "fist":
            compass_key = "FIST"
        else:
            compass_key = dir8_key

        self.last_compass_key = compass_key

        now = time.time()
        if now - self._last_print_t >= (1.0 / max(1e-6, self.print_hz)):
            self._last_print_t = now
            self._print_status()

    def _print_status(self) -> None:
        print("\033[2J\033[H", end="")  # clear + home
        print("Live EMG Inference (Myo RAW 200Hz) — Compass (aggregated)")
        print(
            f"cfg: window={self.window_s:.3f}s, step={self.step_s:.3f}s, fs={self.fs_hz:.1f}Hz, cutoff={self.cutoff_hz:.2f}Hz | "
            f"dir_temp={self.dir_temp:.2f} | agg_n={self.aggregate_n}"
        )
        print(f"device={self.device} | update={self.print_hz:.1f} Hz")
        print("-" * 60)

        # show aggregated prediction as primary
        top_idx_inst = int(np.argmax(self.last_probs6))
        top_p_inst = float(self.last_probs6[top_idx_inst])
        print(f"TOP (inst): {self.last_top_label_inst.upper():<10s} ({top_p_inst * 100:5.1f}%)")
        print(f"TOP (mode): {self.last_top_label_mode.upper():<10s} (over last {len(self._pred_hist)}/{self.aggregate_n})")

        print("-" * 60)
        print(COMPASS.get(self.last_compass_key, COMPASS["FULL"]))
        print("-" * 60)

        # Bars in requested order: Neutral, North, South, East, West, Fist
        probs_by_label = {lab: float(self.last_probs6[i]) for i, lab in enumerate(self.labels)}
        print("6-way probs:")
        print(render_probs_in_order(DISPLAY_ORDER6, probs_by_label, width=30))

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
    p = argparse.ArgumentParser(description="Live Myo RAW inference with emoji compass + fixed-order bars.")
    p.add_argument("--ckpt", type=str, required=True, help="Path to .pt checkpoint.")
    p.add_argument("--device", type=str, default="cuda", help="cuda | cpu | cuda:0 etc.")
    p.add_argument("--print_hz", type=float, default=10.0, help="UI refresh rate (Hz).")
    p.add_argument("--timeout", type=float, default=0.1, help="Serial read timeout (seconds).")

    p.add_argument("--window", type=float, default=None, help="Override window_duration_s (seconds).")
    p.add_argument("--step", type=float, default=None, help="Override step_duration_s (seconds).")
    p.add_argument("--fs", type=float, default=None, help="Override sampling_rate (Hz).")
    p.add_argument("--cutoff", type=float, default=None, help="Override envelope cutoff (Hz).")

    p.add_argument("--dir_temp", type=float, default=1.0, help="Direction temperature (lower=sharper).")
    p.add_argument("--aggregate_n", type=int, default=1, help="Running mode window for label + dir logits.")

    args = p.parse_args()

    runner = LiveMyoCompass(
        ckpt_path=args.ckpt,
        device=args.device,
        print_hz=args.print_hz,
        serial_timeout_s=args.timeout,
        override_window_s=args.window,
        override_step_s=args.step,
        override_fs_hz=args.fs,
        override_cutoff_hz=args.cutoff,
        dir_temp=args.dir_temp,
        aggregate_n=args.aggregate_n,
    )

    print("Connecting Myo (RAW)...", flush=True)
    runner.connect()
    runner.run_forever()


if __name__ == "__main__":
    main()

