"""
train.py

Minimal training script for EMG -> class MLP classifier.

Features:
- Loads one or many CSVs for train/val (comma-separated paths)
- Builds EMGWindowDataset (windowing + normalization) from data.py
- Trains MLP from model.py
- Saves:
    - best checkpoint (by val accuracy) to out_dir/best.pt
    - last checkpoint to out_dir/last.pt
    - normalization stats to out_dir/norm_stats.json
    - config + label mapping to out_dir/config.json
- Minimal Weights & Biases logging (wandb) with modes: online/offline/disabled

Example:
  python train.py --train_csv data/train.csv --val_csv data/val.csv

Or multiple sessions:
  python train.py --train_csv data/s1.csv,data/s2.csv --val_csv data/s3.csv
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from dataclasses import asdict
from typing import List, Optional, Tuple, Union

import numpy as np
import torch
from torch.utils.data import DataLoader

from config import MLPConfig
from data import EMGWindowDataset, NormalizationStats, load_and_concat_csvs, make_train_val_datasets
from model import build_model_from_config, count_parameters, make_loss_fn, make_optimizer


# ------------------------- utils -------------------------

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Determinism (can be slower, but stable)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class WandbLogger:
    """
    Minimal W&B wrapper that becomes a no-op if wandb_mode == "disabled"
    or wandb isn't installed.
    """
    def __init__(self, cfg: MLPConfig, extra_config: Optional[dict] = None):
        self.enabled = cfg.wandb_mode != "disabled"
        self._wandb = None
        self.run = None

        if not self.enabled:
            return

        try:
            import wandb  # type: ignore
            self._wandb = wandb
        except Exception as e:
            print(f"[wandb] Not available ({e}). Continuing without wandb logging.")
            self.enabled = False
            return

        run_name = cfg.run_name or time.strftime("%Y%m%d_%H%M%S")
        cfg_dict = cfg.to_dict() if hasattr(cfg, "to_dict") else asdict(cfg)
        if extra_config:
            cfg_dict.update(extra_config)

        self.run = self._wandb.init(
            project=cfg.wandb_project,
            entity=cfg.wandb_entity,
            name=run_name,
            mode=cfg.wandb_mode,  # "online" or "offline"
            config=cfg_dict,
        )

    def log(self, metrics: dict, step: Optional[int] = None):
        if not self.enabled or self.run is None:
            return
        self._wandb.log(metrics, step=step)

    def finish(self):
        if not self.enabled or self.run is None:
            return
        self.run.finish()


@torch.no_grad()
def evaluate(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> Tuple[float, float]:
    """
    Returns (avg_loss, accuracy)
    """
    model.eval()
    loss_fn = make_loss_fn()

    total_loss = 0.0
    total_correct = 0
    total = 0

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)

        logits = model(x)
        loss = loss_fn(logits, y)

        total_loss += float(loss.item()) * x.size(0)
        preds = logits.argmax(dim=-1)
        total_correct += int((preds == y).sum().item())
        total += int(x.size(0))

    avg_loss = total_loss / max(total, 1)
    acc = total_correct / max(total, 1)
    return avg_loss, acc


def save_json(path: str, obj: dict):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def parse_csv_list(s: str) -> List[str]:
    # allow comma-separated paths, ignore empties
    return [p.strip() for p in s.split(",") if p.strip()]


# ------------------------- training -------------------------

def train(cfg: MLPConfig, train_csvs: List[str], val_csvs: List[str], device: torch.device):
    set_seed(cfg.seed)
    os.makedirs(cfg.out_dir, exist_ok=True)

    # Build datasets (stats computed on train only)
    train_ds, val_ds, stats = make_train_val_datasets(
        train_csvs=train_csvs,
        val_csvs=val_csvs,
        labels=cfg.labels,
        window_size=cfg.window_size,
        window_reduce=cfg.window_reduce,
        normalize_emg=cfg.normalize_emg,
        enforce_contiguous_emg_index=cfg.enforce_contiguous_emg_index,
        enforce_label_consistency=cfg.enforce_label_consistency,
    )

    # DataLoaders
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    # Model / optim
    model = build_model_from_config(cfg).to(device)
    optimizer = make_optimizer(cfg, model)
    loss_fn = make_loss_fn()

    print(f"Device: {device}")
    print(f"Train windows: {len(train_ds)} | Val windows: {len(val_ds)}")
    print(f"Model params: {count_parameters(model):,}")
    print(f"Classes ({len(cfg.labels)}): {cfg.labels}")

    # Save config + stats
    save_json(os.path.join(cfg.out_dir, "config.json"), {
        "config": cfg.to_dict(),
        "labels": cfg.labels,
        "class_to_idx": train_ds.class_to_idx,
        "train_csvs": train_csvs,
        "val_csvs": val_csvs,
    })
    save_json(os.path.join(cfg.out_dir, "norm_stats.json"), stats.to_dict())

    # wandb
    wb = WandbLogger(cfg, extra_config={
        "num_classes": len(cfg.labels),
        "num_train_windows": len(train_ds),
        "num_val_windows": len(val_ds),
        "model_params": count_parameters(model),
    })

    best_val_acc = -1.0
    best_epoch = -1

    global_step = 0
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        epoch_loss = 0.0
        epoch_correct = 0
        epoch_total = 0

        t0 = time.time()
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            optimizer.step()

            bs = x.size(0)
            epoch_loss += float(loss.item()) * bs
            preds = logits.argmax(dim=-1)
            epoch_correct += int((preds == y).sum().item())
            epoch_total += int(bs)

            # minimal per-step wandb logging (lightweight)
            if wb.enabled and (global_step % 50 == 0):
                wb.log({
                    "train/loss_step": float(loss.item()),
                    "train/acc_step": float((preds == y).float().mean().item()),
                    "epoch": epoch,
                }, step=global_step)

            global_step += 1

        train_loss = epoch_loss / max(epoch_total, 1)
        train_acc = epoch_correct / max(epoch_total, 1)

        val_loss, val_acc = evaluate(model, val_loader, device)

        dt = time.time() - t0
        print(
            f"Epoch {epoch:4d}/{cfg.epochs} | "
            f"train loss {train_loss:.4f} acc {train_acc:.4f} | "
            f"val loss {val_loss:.4f} acc {val_acc:.4f} | "
            f"{dt:.1f}s"
        )

        wb.log({
            "train/loss": train_loss,
            "train/acc": train_acc,
            "val/loss": val_loss,
            "val/acc": val_acc,
            "epoch": epoch,
            "time/epoch_s": dt,
            "lr": float(optimizer.param_groups[0]["lr"]),
        }, step=global_step)

        # Save last checkpoint each epoch (minimal, but handy)
        last_path = os.path.join(cfg.out_dir, "last.pt")
        torch.save({
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "config": cfg.to_dict(),
            "labels": cfg.labels,
            "class_to_idx": train_ds.class_to_idx,
            "norm_stats": stats.to_dict(),
            "train_csvs": train_csvs,
            "val_csvs": val_csvs,
        }, last_path)

        # Best checkpoint by val accuracy
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_path = os.path.join(cfg.out_dir, "best.pt")
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "config": cfg.to_dict(),
                "labels": cfg.labels,
                "class_to_idx": train_ds.class_to_idx,
                "norm_stats": stats.to_dict(),
                "train_csvs": train_csvs,
                "val_csvs": val_csvs,
                "best_val_acc": best_val_acc,
            }, best_path)

    print(f"Done. Best val acc: {best_val_acc:.4f} @ epoch {best_epoch}")
    wb.log({"best/val_acc": best_val_acc, "best/epoch": best_epoch}, step=global_step)
    wb.finish()


# ------------------------- CLI -------------------------

def main():
    parser = argparse.ArgumentParser(description="Train MLP classifier on Myo EMG windows")
    parser.add_argument("--train_csv", type=str, required=True,
                        help="Comma-separated list of training CSV paths")
    parser.add_argument("--val_csv", type=str, required=True,
                        help="Comma-separated list of validation CSV paths")

    # Common overrides
    parser.add_argument("--out_dir", type=str, default=None)
    parser.add_argument("--run_name", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight_decay", type=float, default=None)
    parser.add_argument("--window_size", type=int, default=None)
    parser.add_argument("--window_reduce", type=str, choices=["mean", "last"], default=None)
    parser.add_argument("--no_normalize", action="store_true")
    parser.add_argument("--no_label_consistency", action="store_true")
    parser.add_argument("--no_contiguous", action="store_true")

    parser.add_argument("--wandb_mode", type=str, choices=["online", "offline", "disabled"], default=None)

    parser.add_argument("--device", type=str, default=None, help='e.g. "cuda", "cpu", "cuda:0"')

    args = parser.parse_args()

    cfg = MLPConfig()

    # Apply overrides
    if args.out_dir is not None:
        cfg.out_dir = args.out_dir
    if args.run_name is not None:
        cfg.run_name = args.run_name
    if args.epochs is not None:
        cfg.epochs = args.epochs
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.lr is not None:
        cfg.lr = args.lr
    if args.weight_decay is not None:
        cfg.weight_decay = args.weight_decay
    if args.window_size is not None:
        cfg.window_size = args.window_size
    if args.window_reduce is not None:
        cfg.window_reduce = args.window_reduce  # type: ignore
    if args.no_normalize:
        cfg.normalize_emg = False
    if args.no_label_consistency:
        cfg.enforce_label_consistency = False
    if args.no_contiguous:
        cfg.enforce_contiguous_emg_index = False
    if args.wandb_mode is not None:
        cfg.wandb_mode = args.wandb_mode

    train_csvs = parse_csv_list(args.train_csv)
    val_csvs = parse_csv_list(args.val_csv)

    if args.device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    train(cfg, train_csvs, val_csvs, device)


if __name__ == "__main__":
    main()

