"""
Main Entry-Point Training and Evaluation Script.
Parses model configs, generates or loads datasets, initiates the trainer,
and plots flagship publication-ready multi-panel figures.
"""

import sys
import os
# Programmatically enable PyTorch MPS CPU fallback for unsupported operators (like aten::remainder)
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import argparse
from pathlib import Path
import pandas as pd
import torch
from torch.utils.data import DataLoader

# Add src folder to system path dynamically to allow robust internal imports
sys.path.append(str(Path(__file__).parent.resolve()))

from src.config import load_config
from src.models.backbone import make_model
from src.data.dataset import TimeSeriesDataset
from src.data.pipeline import (
    read_data_file, compute_global_stats,
    generate_synthetic_sine, generate_gaussian_noise, generate_lorenz_attractor
)
from src.training.trainer import Trainer
from src.utils import calculate_evaluation_metrics
from src.plotting import plot_training_loss, plot_joint_evaluation_figure


def run_pipeline(data_source: str = "synthetic_sine", config_dir: str = "configs"):
    """
    Executes the end-to-end training and evaluation pipeline.
    """
    # 1. Load Configurations
    config = load_config(config_dir)
    print("Configurations loaded successfully.")

    # 2. Prepare Data Source (Dynamic Synthetic vs. Disk Files)
    print(f"Preparing data source: {data_source}...")
    if data_source == "synthetic_sine":
        df = generate_synthetic_sine(num_points=12000)
    elif data_source == "synthetic_gaussian":
        df = generate_gaussian_noise(num_points=12000)
    elif data_source == "synthetic_lorenz":
        df = generate_lorenz_attractor(steps=12000)
    else:
        # Load from disk (e.g. data_source is a path to a monthly or daily .pt file)
        path = Path(data_source)
        if not path.exists():
            raise FileNotFoundError(f"Data file not found: {path.resolve()}")
        df = read_data_file(str(path), config.data.column_names)

    # 3. Dynamic Chronological Train / Val / Test Split (3-Way Split)
    total_len = len(df)
    train_idx = int(0.7 * total_len)
    val_idx = int(0.85 * total_len)

    train_df = df.iloc[:train_idx].reset_index(drop=True)
    val_df = df.iloc[train_idx:val_idx].reset_index(drop=True)
    test_df = df.iloc[val_idx:].reset_index(drop=True)

    print(f"Data split sizes -> Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")

    # 4. Handle Global Normalization Statistics
    global_mean = None
    global_std = None
    
    if not config.model.non_stationary:
        # Stationary Mode: Calculate stats strictly over the training dataframe
        print("Calculating training stats for global normalization...")
        # Exclude DOY/TOD columns from calculation if they exist
        calc_cols = [c for c in train_df.columns if c not in ["DOY_frac", "TOD_frac"]]
        train_features = train_df[calc_cols].values
        
        global_mean = torch.tensor(train_features.mean(axis=0), dtype=torch.float32)
        global_std = torch.tensor(train_features.std(axis=0), dtype=torch.float32)

    # Detect feature length dynamically based on whether temporal columns are present
    if "DOY_frac" in train_df.columns and "TOD_frac" in train_df.columns:
        feature_length = len(train_df.columns) - 2
    else:
        feature_length = len(train_df.columns)
    print(f"Detected feature length: {feature_length}")

    # 5. Instantiate Datasets and DataLoaders
    # The Dataset automatically auto-detects temporal fractions (use_temporal_encodings)
    train_dataset = TimeSeriesDataset(
        train_df,
        history_length=config.data.history_length,
        prediction_horizon=config.data.prediction_horizon,
        feature_length=feature_length,
        stride=config.data.stride,
        mean=global_mean,
        std=global_std
    )

    val_dataset = TimeSeriesDataset(
        val_df,
        history_length=config.data.history_length,
        prediction_horizon=config.data.prediction_horizon,
        feature_length=feature_length,
        stride=config.data.stride,
        mean=global_mean,
        std=global_std
    )

    test_dataset = TimeSeriesDataset(
        test_df,
        history_length=config.data.history_length,
        prediction_horizon=config.data.prediction_horizon,
        feature_length=feature_length,
        stride=1,
        mean=global_mean,
        std=global_std
    )

    train_loader = DataLoader(train_dataset, batch_size=config.data.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config.data.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=config.data.batch_size, shuffle=False)

    # 6. Instantiate Backbone Model & Trainer
    print("Compiling model backbone...")
    model = make_model(
        is_decoder_only=config.model.is_decoder_only,
        non_stationary=config.model.non_stationary,
        flat=config.model.flat,
        history_length=config.data.history_length,
        prediction_horizon=config.data.prediction_horizon,
        feature_length=feature_length,
        N=config.model.N,
        d_model=config.model.d_model,
        d_ff=config.model.d_ff,
        h=config.model.h,
        dropout=config.model.dropout,
        use_temporal_encodings=train_dataset.use_temporal_encodings
    )

    # 7. Model Dependency Injection: Pass model as input into Trainer
    trainer = Trainer(config, device=config.model.device)
    model, run_dir = trainer.fit(
        model, 
        train_loader, 
        val_loader, 
        experiment_name=f"forecast_{data_source.split('/')[-1].split('.')[0]}"
    )

    # 8. Unbiased Final Testing Evaluation
    print("Executing final held-out testing validation...")
    model.load_state_dict(torch.load(str(run_dir / "best_model.pt")))
    model.eval()
    
    test_preds = []
    test_truths = []
    
    with torch.no_grad():
        for batch in test_loader:
            src, tgt, enc_src, enc_tgt = [b.to(trainer.device) for b in batch]
            
            if config.model.is_decoder_only:
                pred = model(src, enc_src)
            else:
                pred = model(src, tgt)
                
            if config.model.non_stationary:
                # pred is a tuple of (mean, log_sigma) under NS models
                pred_val = pred[0]
            else:
                pred_val = pred
                
            test_preds.append(pred_val.cpu())
            test_truths.append(tgt.cpu())

    # Stack results
    test_preds = torch.cat(test_preds, dim=0)
    test_truths = torch.cat(test_truths, dim=0)

    # Reshape flattened channels back to [Samples, SeqLen, features]
    if config.model.flat:
        samples_count = test_preds.size(0)
        # Squeeze sequence dims and reshape
        test_preds = test_preds.squeeze(-1).reshape(samples_count, -1, feature_length)
        test_truths = test_truths.squeeze(-1).reshape(samples_count, -1, feature_length)

    # Select final time step prediction for DMS metrics matching
    pred_step = test_preds[:, -1, :].contiguous().clone()  # Shape [Samples, features]
    truth_step = test_truths[:, -1, :].contiguous().clone()

    # 9. De-normalize if global normalization was active
    if not config.model.non_stationary and global_mean is not None:
        print("Restoring training statistics for stationary predictions...")
        pred_step = (pred_step * global_std) + global_mean
        truth_step = (truth_step * global_std) + global_mean

    # 10. Compute Geoscientific Metrics & Save Flagship Plot
    feature_names = [c for c in test_df.columns if c not in ["DOY_frac", "TOD_frac"]]
    
    metrics = calculate_evaluation_metrics(pred_step, truth_step)
    
    # Save evaluation plots using unified metrics dictionary
    plot_training_loss(str(run_dir / "metrics.csv"), str(run_dir / "plots" / "loss_curves.pdf"))
    
    plot_joint_evaluation_figure(
        pred_step, 
        truth_step, 
        feature_names, 
        metrics, 
        str(run_dir / "plots" / "prediction_line_scatter_kldiv.pdf")
    )
    
    # Print clean terminal report
    print("\n==========================================")
    print("HELD-OUT TEST SET EVALUATION REPORT")
    print("==========================================")
    for idx, name in enumerate(feature_names):
        print(f"Feature: {name:25s} | NSE: {metrics['nse'][idx]:.4f} | D_KL: {metrics['D_KL'][idx]:.4f} | RMSE: {metrics['rmse'][idx]:.4f}")
    print("==========================================\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multivariate Time Series Forecasting Runner")
    parser.add_argument(
        "--data", 
        type=str, 
        default="synthetic_sine",
        help="Data path (.pt/.data) or synthetic type ('synthetic_sine', 'synthetic_gaussian', 'synthetic_lorenz')"
    )
    parser.add_argument("--config_dir", type=str, default="configs", help="Configuration folder path")
    args = parser.parse_args()

    run_pipeline(data_source=args.data, config_dir=args.config_dir)
