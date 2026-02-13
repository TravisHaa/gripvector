"""
train.py
"""

import datetime
import random
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import numpy.typing as npt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import Optimizer, AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LRScheduler
from tqdm import trange, tqdm

from .config import UNetEncoderConfig
from .data import EMGDataset
from .unet_encoder import UnetEncoder, adamw_param_groups


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class WandbLogger:
    """
    Minimal W&B wrapper that becomes a no-op if `wandb` is False in config or wandb isn't installed.
    """

    def __init__(self, config: UNetEncoderConfig):
        if not config.wandb:
            self.enabled: bool = False
            self.name: str = datetime.datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
            self.save_dir: Path = Path(config.run_dir) / self.name
            self.save_dir.mkdir(parents=True, exist_ok=True)
            print(f"W&B disabled. Saving checkpoints at {self.save_dir}.")
            return
        self.enabled = config.wandb

        try:
            import wandb

            self._wandb = wandb
        except Exception as e:
            self.enabled = False
            self.name: str = datetime.datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
            self.save_dir: Path = Path(config.run_dir) / self.name
            self.save_dir.mkdir(parents=True, exist_ok=True)
            print(
                f"[wandb] Not available ({e}). Continuing without wandb logging. Saving checkpoints at {self.save_dir}."
            )
            return

        self.log_every: int = config.log_every
        self.run = self._wandb.init(project=config.wandb_project, config=asdict(config))
        self.name: str = self.run.name
        self.save_dir: Path = Path(config.run_dir) / self.name
        self.save_dir.mkdir(parents=True, exist_ok=True)
        print(f"W&B enabled. Saving checkpoints at {self.save_dir}.")

    def log(self, metrics: dict, step: int) -> None:
        if not self.enabled:
            return
        self._wandb.log(metrics, step=step)

    def save(
        self,
        epoch: int,
        model: nn.Module,
        optimizer: Optimizer,
        scheduler: LRScheduler,
        config: UNetEncoderConfig,
        norm_stats: dict[str, npt.NDArray],
        eval_acc: float,
        best: bool = False,
    ) -> None:
        if best:
            name: str = f"BEST_acc{int(eval_acc * 100)}"
        else:
            name: str = f"ep{epoch}_acc{int(eval_acc * 100)}"
        path: Path = self.save_dir / f"{name}.pt"
        torch.save(
            {
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "config": asdict(config),
                "norm_stats": norm_stats,
                "eval_acc": eval_acc,
            },
            path,
        )

    def finish(self):
        if not self.enabled:
            return
        self.run.finish()


@torch.no_grad()
def evaluate(
    model: nn.Module, loader: DataLoader, loss_fn: nn.Module, device: torch.device
) -> tuple[float, float]:
    """
    Returns (avg_loss, accuracy)
    """
    model.eval()
    total_loss: float = 0.0
    total_correct: int = 0
    total: int = 0

    for x, y in loader:
        x: torch.Tensor = x.to(device)
        y: torch.Tensor = y.to(device)

        logits: torch.Tensor = model(x)
        loss: torch.Tensor = loss_fn(logits, y)

        total_loss += loss.item() * x.size(0)
        total_correct += (logits.argmax(dim=1) == y).sum().item()
        total += x.size(0)

    return total_loss / total, total_correct / total


def _train_one_epoch(
    epoch: int,
    global_step: int,
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
    optimizer: Optimizer,
    device: torch.device,
    logger: WandbLogger,
    grad_clip: float | None,
) -> tuple[int, float, float]:
    """
    forward -> loss -> backward -> step.
    Returns (num_steps, avg_loss, accuracy) of one epoch.
    """
    model.train()
    total_loss: float = 0.0
    total_correct: int = 0
    total: int = 0

    for x, y in loader:
        x: torch.Tensor = x.to(device)
        y: torch.Tensor = y.to(device)

        optimizer.zero_grad()
        logits: torch.Tensor = model(x)
        loss: torch.Tensor = loss_fn(logits, y)
        loss.backward()

        if grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

        optimizer.step()
        preds: torch.Tensor = logits.argmax(dim=1)
        total_loss += loss.item() * x.size(0)
        total_correct += (preds == y).sum().item()
        total += x.size(0)

        if logger.enabled and (global_step % logger.log_every == 0):
            logger.log(
                {
                    "train/loss_step": float(loss.item()),
                    "train/acc_step": float((preds == y).float().mean().item()),
                    "epoch": epoch,
                },
                step=global_step,
            )
        global_step += 1

    return global_step, total_loss / total, total_correct / total


def train(config: UNetEncoderConfig):
    """
    Returns (avg_loss, accuracy) of one epoch.
    """
    device: torch.device = torch.device(config.device)
    model: nn.Module = UnetEncoder(config.num_classes, config.Cin, config.base)

    train_set: EMGDataset = EMGDataset(
        config.train_csvs,  # type: ignore
        config.window_duration_s,
        config.step_duration_s,
        config.sampling_rate,
    )
    norm_stats: dict[str, npt.NDArray] = train_set.stats
    train_loader: DataLoader = DataLoader(train_set, batch_size=config.batch_size)
    eval_loader: DataLoader = DataLoader(
        EMGDataset(
            config.eval_csvs,  # type: ignore
            config.window_duration_s,
            config.step_duration_s,
            config.sampling_rate,
        )
    )

    loss_fn: nn.Module = nn.CrossEntropyLoss()
    optimizer: Optimizer = AdamW(
        params=adamw_param_groups(model, weight_decay=config.weight_decay), lr=config.lr
    )
    scheduler: LRScheduler = CosineAnnealingLR(optimizer, T_max=config.num_epochs)

    logger: WandbLogger = WandbLogger(config)

    model.train()
    model.to(config.device)

    best_epoch: int = -1
    best_eval_acc: float = -1.0
    global_step: int = 0
    for epoch in trange(config.num_epochs):
        t0: float = time.time()
        global_step, train_loss, train_acc = _train_one_epoch(
            epoch,
            global_step,
            model,
            train_loader,
            loss_fn,
            optimizer,
            device,
            logger,
            config.grad_clip,
        )
        eval_loss, eval_acc = evaluate(model, eval_loader, loss_fn, device)
        scheduler.step()
        dt: float = time.time() - t0
        tqdm.write(
            f" Epoch {epoch:<3} | "\
            f"Train: loss = {train_loss:.3f}, acc = {train_acc * 100:5.1f}% | "\
            f"Eval: loss = {eval_loss:.3f}, acc = {eval_acc * 100:5.1f}% | "\
            f"Avg LR: {torch.tensor(scheduler.get_last_lr()).mean().item():.1e}"
        )

        logger.save(
            epoch,
            model,
            optimizer,
            scheduler,
            config,
            norm_stats,
            eval_acc,
        )

        if eval_acc > best_eval_acc:
            best_epoch = epoch
            best_eval_acc = eval_acc
            logger.save(
                best_epoch,
                model,
                optimizer,
                scheduler,
                config,
                norm_stats,
                best_eval_acc,
                best=True,
            )

        if logger.enabled:
            logger.log(
                {
                    "train/loss": train_loss,
                    "train/acc": train_acc,
                    "eval/loss": eval_loss,
                    "eval/acc": eval_acc,
                    "epoch": epoch,
                    "time/epoch_s": dt,
                    "lr": float(optimizer.param_groups[0]["lr"]),
                },
                step=global_step,
            )

    print(f"Done. Best Eval Acc: {best_eval_acc:.4f} @ Epoch {best_epoch}")
    if logger.enabled:
        logger.log(
            {
                "best/eval_acc": best_eval_acc,
                "best/epoch": best_epoch,
            },
            step=global_step,
        )
    logger.finish()
