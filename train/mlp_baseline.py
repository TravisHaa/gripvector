import torch.nn as nn
from gripvector import TrainingConfig, MLPConfig, train, MLP, EMGDataset


model_config: MLPConfig = MLPConfig(
    layer_dims=(256, 128, 64),
    dropout=0.2,
    activation=nn.GELU(),
    train_csvs=tuple(f"data/andy_20260211_train{i}.csv" for i in range(1, 6)),
    eval_csvs="data/andy_20260211_test.csv",
    window_duration_s=0.1,
    step_duration_s=0.5,
    sampling_rate=200.0,
    num_classes=6
)

training_config: TrainingConfig = TrainingConfig(
    # Training
    num_epochs=1000,
    batch_size=1024,
    seed=42,
    lr=1e-4,
    weight_decay=1e-3,
    grad_clip=None,
    device="cuda",
    # Logging
    run_dir="runs",
    wandb=True,
    wandb_project="gripvector",
    log_every=500,
)

model: MLP = MLP(model_config)
train_set: EMGDataset = EMGDataset(
    model_config.train_csvs,
    model_config.window_duration_s, # type: ignore
    model_config.step_duration_s, # type: ignore
    model_config.sampling_rate, # type: ignore
)
eval_set: EMGDataset = EMGDataset(
    model_config.eval_csvs,
    model_config.window_duration_s, # type: ignore
    model_config.step_duration_s, # type: ignore
    model_config.sampling_rate, # type: ignore
    training_stats=train_set.stats,
)

train(
    model=model,
    train_set=train_set,
    eval_set=eval_set,
    norm_stats=train_set.stats,
    training_config=training_config,
)
