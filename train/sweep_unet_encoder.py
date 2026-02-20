import argparse
import torch.nn as nn
import wandb

from gripvector import (
    TrainingConfig,
    UnetEncoderConfig,
    concat_datasets,
    UnetEncoder,
    train,
)

parser = argparse.ArgumentParser()
parser.add_argument(
    "-s",
    "--sweep_id",
    help="ID of existing sweep to join",
)
args = parser.parse_args()

# ----------------------------
# Sweep configuration
# ----------------------------
SWEEP_CONFIG = {
    "method": "bayes",  # or "random" to start
    "metric": {"name": "eval/acc", "goal": "maximize"},
    "parameters": {
        # Window sizes around the sweet spot for static holds
        "window_duration_s": {"values": [0.20, 0.25, 0.30, 0.35, 0.40, 0.45]},
        # Hop as a ratio of window (computed in code)
        "hop_ratio": {
            "values": [0.5, 1.0, 1.25, 1.5]
        },  # 50% overlap, none, 25% skip, 50% skip
        # Capacity
        "base": {"values": [32, 48, 56, 64]},
        # Head shapes
        "mlp_hidden_dims": {"values": [(128,), (256,), (256, 128), (128, 64)]},
        # Regularization (avoid 0.8 here unless you specifically want it)
        "dropout": {"values": [0.0, 0.1, 0.2, 0.3, 0.5]},
        # Batch size: avoid too huge if you have limited windows
        "batch_size": {"values": [512, 1024, 2048, 4096]},
        # AdamW regularization: log-uniform is best
        "weight_decay": {
            "distribution": "log_uniform_values",
            "min": 1e-4,
            "max": 2e-2,
        },
        # Stability
        "grad_clip": {"values": [None, 0.5, 1.0, 2.0]},
    },
}

SESSIONS = range(1, 5)


# ----------------------------
# Sweep entry point
# ----------------------------
def sweep_train():
    run = wandb.init()
    cfg = wandb.config

    # ----- Model config -----
    model_config = UnetEncoderConfig(
        train_csvs=tuple(
            f"data/andy_session{s}_train{i}.csv" for i in range(1, 6) for s in SESSIONS
        )
        + tuple(
            f"data/xu_session{s}_train{i}.csv" for i in range(1, 6) for s in SESSIONS
        )
        + tuple(
            f"data/matthew_session{s}_train{i}.csv"
            for i in range(1, 5)
            for s in range(1, 6)
        ),
        eval_csvs=tuple(f"data/andy_session{s}_test.csv" for s in SESSIONS)
        + tuple(f"data/xu_session{s}_test.csv" for s in SESSIONS)
        + tuple(f"data/matthew_session{s}_test.csv" for s in range(1, 6)),
        window_duration_s=float(cfg.window_duration_s),
        step_duration_s=float(cfg.window_duration_s) * float(cfg.hop_ratio),
        sampling_rate=200.0,
        num_classes=6,
        Cin=8,
        base=int(cfg.base),
        mlp_hidden_dims=tuple(cfg.mlp_hidden_dims),
        dropout=float(cfg.dropout),
        activation=nn.GELU(),
    )

    # ----- Training config -----
    training_config = TrainingConfig(
        num_epochs=100,
        batch_size=int(cfg.batch_size),
        seed=42,
        lr=1e-4,  # not sweeping LR
        weight_decay=float(cfg.weight_decay),
        grad_clip=cfg.grad_clip,
        device="cuda",
        run_dir="runs",
        wandb=True,
        wandb_project="gripvector",
        log_every=50,
    )

    # ----- Datasets -----
    model = UnetEncoder(model_config)

    train_set, eval_set, norm_stats = concat_datasets(model_config)

    # ----- Train -----
    train(
        model=model,
        train_set=train_set,
        eval_set=eval_set,
        norm_stats=norm_stats,
        training_config=training_config,
    )

    run.finish()


if __name__ == "__main__":
    if args.sweep_id:
        sweep_id = args.sweep_id
    else:
        sweep_id = wandb.sweep(SWEEP_CONFIG, project="gripvector")
    wandb.agent(sweep_id, function=sweep_train)
