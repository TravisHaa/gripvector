from gripvector import UNetEncoderConfig, train

config: UNetEncoderConfig = UNetEncoderConfig(
    # Data
    normalize_emg= True,
    train_csvs= tuple(f'data/train{i}.csv' for i in range(1, 6)),
    eval_csvs= 'data/test.csv',
    window_duration_s=0.25,
    step_duration_s=0.10,
    sampling_rate=200.0,

    # Architecture
    num_classes=6,
    Cin=8,
    base=64,

    # Training
    num_epochs=100,
    batch_size=256,
    seed=42,
    lr=1e-4,
    weight_decay=1e-3,
    grad_clip=None,
    device="cuda",

    # Logging
    run_dir="runs",
    wandb=True,
    wandb_project="gripvector",
    log_every=50,
)

train(config)
