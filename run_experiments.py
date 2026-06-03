"""
Master Control Panel Runner for Manuscript Paper Experiments.
Coordinates synthetic and real datasets, configures baseline models,
and saves results in clean, organized experiment subdirectories.
"""
import sys
import os
# Programmatically enable PyTorch MPS CPU fallback for unsupported operators (like aten::remainder)
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import argparse
import copy
import datetime
import glob
import gc
import json
import numpy as np
import torch
import pandas as pd
from pathlib import Path
from torch.utils.data import DataLoader

# Add root folder dynamically to system path
sys.path.append(str(Path(__file__).parent.resolve()))

from src.config import load_config
from src.models.backbone import make_model
from src.data.dataset import TimeSeriesDataset, denormalize_data
from src.data.pipeline import generate_gaussian_noise, generate_synthetic_sine, generate_lorenz_attractor, read_data_file
from src.training.trainer import Trainer
from src.training.losses import DeterministicMSELoss, ProbabilisticGaussianNLLLoss
from src.utils import calculate_evaluation_metrics
from src.plotting import plot_training_loss, plot_joint_evaluation_figure, plot_lorenz_3d_figure, plot_multimodel_comparison_figure, plot_pairwise_scatter_matrix, plot_lagged_mutual_information, compute_lagged_mutual_information

def run_gaussian_noise_experiment(config_dir="configs", save_predictions=True, epochs: int = 200):
    """
    Executes the Gaussian Noise experiment (Section 4.1 of the paper).
    Trains a Flat NS-DoT model on 3D Gaussian noise with linear and quadratic trends,
    using MSE loss as the target optimization criterion.
    """
    print("\n" + "="*50)
    print("RUNNING EXPERIMENT: GAUSSIAN NOISE (Section 4.1)")
    print("="*50)

    # 1. Load Configurations and override for Gaussian Baseline
    config = load_config(config_dir)
    config.model.is_decoder_only = True
    config.model.non_stationary = True
    config.model.flat = True
    config.data.epochs = epochs

    # Setup direct clean run directory
    final_exp_dir = Path("experiments") / "gaussian_noise"
    final_exp_dir.mkdir(parents=True, exist_ok=True)
    clean_run_dir = final_exp_dir / datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    clean_run_dir.mkdir(parents=True, exist_ok=True)

    # 2. Generate 3D Gaussian Noise Data
    print("Generating 3D Gaussian noise with non-stationary trends...")
    df = generate_gaussian_noise(num_points=10000)

    # 3. 80:20 Train:Test Chronological Split (with 70% Train, 10% Val, 20% Test)
    total_len = len(df)
    train_idx = int(0.70 * total_len)
    val_idx = int(0.80 * total_len)
    
    train_df = df.iloc[:train_idx].reset_index(drop=True)
    val_df = df.iloc[train_idx:val_idx].reset_index(drop=True)
    test_df = df.iloc[val_idx:].reset_index(drop=True)
    
    feature_length = len(df.columns)
    print(f"Data split sizes -> Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)} | Features: {feature_length}")

    # 4. Instantiate Datasets and Dataloaders (no temporal encodings)
    train_dataset = TimeSeriesDataset(
        train_df,
        history_length=config.data.history_length,
        prediction_horizon=config.data.prediction_horizon,
        feature_length=feature_length,
        stride=config.data.stride,
        use_temporal_encodings=False
    )
    
    val_dataset = TimeSeriesDataset(
        val_df,
        history_length=config.data.history_length,
        prediction_horizon=config.data.prediction_horizon,
        feature_length=feature_length,
        stride=config.data.stride,
        use_temporal_encodings=False
    )
    
    test_dataset = TimeSeriesDataset(
        test_df,
        history_length=config.data.history_length,
        prediction_horizon=config.data.prediction_horizon,
        feature_length=feature_length,
        stride=1,  # Set stride = 1 to get full continuous predictions for publication plots
        use_temporal_encodings=False
    )

    train_loader = DataLoader(train_dataset, batch_size=config.data.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config.data.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=config.data.batch_size, shuffle=False)

    # 5. Compile Model
    print("Compiling Flat NS-DoT model backbone...")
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
        use_temporal_encodings=False
    )

    # 6. Fit using Trainer with MSE Loss
    trainer = Trainer(config, device=config.model.device)
    
    # We use standard MSE loss as requested for the main paper baselines
    loss_func = DeterministicMSELoss()
    
    print("Starting training with Automatic Mixed Precision (AMP) and MSE Loss...")
    model, run_dir = trainer.fit(
        model, 
        train_loader, 
        val_loader=val_loader, 
        experiment_name="gaussian_noise", 
        loss_func=loss_func,
        custom_run_dir=clean_run_dir
    )

    # 7. Unbiased Evaluation on Held-Out Test Set
    print("\nExecuting final evaluation on held-out test set...")
    model.load_state_dict(torch.load(str(run_dir / "best_model.pt")))
    model.eval()

    test_preds = []
    test_truths = []
    
    with torch.no_grad():
        for batch in test_loader:
            src, tgt, enc_src, enc_tgt = [b.to(trainer.device) for b in batch]
            
            # Forward pass under AMP autocasting
            amp_device = "cuda" if trainer.device.type == "cuda" else "cpu"
            amp_dtype = torch.bfloat16 if (trainer.device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.bfloat16
            
            with torch.autocast(device_type=amp_device, dtype=amp_dtype, enabled=config.model.use_amp):
                pred = model(src, enc_src)
                
            # Extract mean prediction under NS model
            pred_val = pred[0] if isinstance(pred, (list, tuple)) else pred
            
            test_preds.append(pred_val.cpu())
            test_truths.append(tgt.cpu())

    test_preds = torch.cat(test_preds, dim=0)
    test_truths = torch.cat(test_truths, dim=0)

    # Reshape back to [Samples, SeqLen, features]
    samples_count = test_preds.size(0)
    test_preds = test_preds.squeeze(-1).reshape(samples_count, -1, feature_length)
    test_truths = test_truths.squeeze(-1).reshape(samples_count, -1, feature_length)

    # Final step DMS prediction metric matching
    pred_step = test_preds[:, -1, :].contiguous().clone()
    truth_step = test_truths[:, -1, :].contiguous().clone()

    # Calculate metrics
    metrics = calculate_evaluation_metrics(pred_step, truth_step)
    
    # Save raw prediction and truth tensors for zero-overhead notebook loading if requested
    if save_predictions:
        torch.save(pred_step, run_dir / "test_preds.pt")
        torch.save(truth_step, run_dir / "test_truths.pt")

    # Save test metrics inside the folder
    metrics_dict = {
        "nse": metrics["nse"].tolist(),
        "D_KL": metrics["D_KL"].tolist(),
        "rmse": metrics["rmse"].tolist(),
        "mae": metrics["mae"].tolist()
    }
    
    with open(run_dir / "test_metrics.json", "w") as f:
        json.dump(metrics_dict, f, indent=4)

    # 7.1 Generate and save vector-grade PDF figures
    print("Generating loss curves and flagship 3-panel evaluation figures...")
    feature_names = list(df.columns)
    
    plot_training_loss(str(run_dir / "metrics.csv"), str(run_dir / "plots" / "loss_curves.pdf"))
    
    plot_joint_evaluation_figure(
        pred_step, 
        truth_step, 
        feature_names, 
        metrics, 
        str(run_dir / "plots" / "prediction_line_scatter_kldiv.pdf"),
        obs_label="Generated",
        x_ticks_vals=(16.0, 20.0),
        x_label="Time"
    )

    # Print evaluation report
    print("\n==========================================")
    print("HELD-OUT TEST SET EVALUATION REPORT (Gaussian)")
    print("==========================================")
    for idx, name in enumerate(feature_names):
        print(f"Feature: {name:25s} | NSE: {metrics_dict['nse'][idx]:.4f} | D_KL: {metrics_dict['D_KL'][idx]:.4f} | RMSE: {metrics_dict['rmse'][idx]:.4f}")
    print("==========================================\n")
    
    print(f"Experiment results and publication figures successfully packaged under: {clean_run_dir.resolve()}")


def run_nonlinear_sine_experiment(config_dir="configs", save_predictions=True, epochs: int = 200):
    """
    Executes the Non-linear Sine experiment.
    Trains a Flat NS-DoT model on 4D synthetic sine waves with amplitude, frequency,
    and noise non-stationarities, using MSE loss.
    """
    print("\n" + "="*50)
    print("RUNNING EXPERIMENT: NON-LINEAR SINE WAVES")
    print("="*50)

    # 1. Load Configurations and override for Sine Baseline
    config = load_config(config_dir)
    config.model.is_decoder_only = True
    config.model.non_stationary = True
    config.model.flat = True
    config.data.epochs = epochs

    # Setup direct clean run directory
    final_exp_dir = Path("experiments") / "nonlinear_sine"
    final_exp_dir.mkdir(parents=True, exist_ok=True)
    clean_run_dir = final_exp_dir / datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    clean_run_dir.mkdir(parents=True, exist_ok=True)

    # 2. Generate 4D Sine Waves Data
    print("Generating 4D non-linear synthetic sine waves...")
    df = generate_synthetic_sine(num_points=10000)

    # 3. 20:80 Train:Test Chronological Split (with 15% Train, 5% Val, 80% Test)
    total_len = len(df)
    train_idx = int(0.15 * total_len)
    val_idx = int(0.20 * total_len)
    
    train_df = df.iloc[:train_idx].reset_index(drop=True)
    val_df = df.iloc[train_idx:val_idx].reset_index(drop=True)
    test_df = df.iloc[val_idx:].reset_index(drop=True)
    
    feature_length = len(df.columns)
    print(f"Data split sizes -> Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)} | Features: {feature_length}")

    # 4. Instantiate Datasets and Dataloaders (no temporal encodings)
    train_dataset = TimeSeriesDataset(
        train_df,
        history_length=config.data.history_length,
        prediction_horizon=config.data.prediction_horizon,
        feature_length=feature_length,
        stride=config.data.stride,
        use_temporal_encodings=False
    )
    
    val_dataset = TimeSeriesDataset(
        val_df,
        history_length=config.data.history_length,
        prediction_horizon=config.data.prediction_horizon,
        feature_length=feature_length,
        stride=config.data.stride,
        use_temporal_encodings=False
    )
    
    test_dataset = TimeSeriesDataset(
        test_df,
        history_length=config.data.history_length,
        prediction_horizon=config.data.prediction_horizon,
        feature_length=feature_length,
        stride=1,  # Set stride = 1 to get full continuous predictions for publication plots
        use_temporal_encodings=False
    )

    train_loader = DataLoader(train_dataset, batch_size=config.data.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config.data.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=config.data.batch_size, shuffle=False)

    # 5. Compile Model
    print("Compiling Flat NS-DoT model backbone...")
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
        use_temporal_encodings=False
    )

    # 6. Fit using Trainer with MSE Loss
    trainer = Trainer(config, device=config.model.device)
    loss_func = DeterministicMSELoss()
    
    print("Starting training with Automatic Mixed Precision (AMP) and MSE Loss...")
    model, run_dir = trainer.fit(
        model, 
        train_loader, 
        val_loader=val_loader, 
        experiment_name="nonlinear_sine", 
        loss_func=loss_func,
        custom_run_dir=clean_run_dir
    )

    # 7. Unbiased Evaluation on Held-Out Test Set
    print("\nExecuting final evaluation on held-out test set...")
    model.load_state_dict(torch.load(str(run_dir / "best_model.pt")))
    model.eval()

    test_preds = []
    test_truths = []
    
    with torch.no_grad():
        for batch in test_loader:
            src, tgt, enc_src, enc_tgt = [b.to(trainer.device) for b in batch]
            
            amp_device = "cuda" if trainer.device.type == "cuda" else "cpu"
            amp_dtype = torch.bfloat16 if (trainer.device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.bfloat16
            
            with torch.autocast(device_type=amp_device, dtype=amp_dtype, enabled=config.model.use_amp):
                pred = model(src, enc_src)
                
            pred_val = pred[0] if isinstance(pred, (list, tuple)) else pred
            test_preds.append(pred_val.cpu())
            test_truths.append(tgt.cpu())

    test_preds = torch.cat(test_preds, dim=0)
    test_truths = torch.cat(test_truths, dim=0)

    samples_count = test_preds.size(0)
    test_preds = test_preds.squeeze(-1).reshape(samples_count, -1, feature_length)
    test_truths = test_truths.squeeze(-1).reshape(samples_count, -1, feature_length)

    pred_step = test_preds[:, -1, :].contiguous().clone()
    truth_step = test_truths[:, -1, :].contiguous().clone()

    metrics = calculate_evaluation_metrics(pred_step, truth_step)
    
    if save_predictions:
        torch.save(pred_step, run_dir / "test_preds.pt")
        torch.save(truth_step, run_dir / "test_truths.pt")

    metrics_dict = {
        "nse": metrics["nse"].tolist(),
        "D_KL": metrics["D_KL"].tolist(),
        "rmse": metrics["rmse"].tolist(),
        "mae": metrics["mae"].tolist()
    }
    
    with open(run_dir / "test_metrics.json", "w") as f:
        json.dump(metrics_dict, f, indent=4)

    # 7.1 Generate and save vector-grade PDF figures
    print("Generating loss curves and flagship 3-panel evaluation figures...")
    feature_names = list(df.columns)
    
    plot_training_loss(str(run_dir / "metrics.csv"), str(run_dir / "plots" / "loss_curves.pdf"))
    plot_joint_evaluation_figure(
        pred_step, 
        truth_step, 
        feature_names, 
        metrics, 
        str(run_dir / "plots" / "prediction_line_scatter_kldiv.pdf"),
        obs_label="Generated",
        x_ticks_vals=(4.0, 20.0),
        ticks_every=2,
        x_label="Time"
    )

    print("\n==========================================")
    print("HELD-OUT TEST SET EVALUATION REPORT (Non-linear Sine)")
    print("==========================================")
    for idx, name in enumerate(feature_names):
        print(f"Feature: {name:25s} | NSE: {metrics_dict['nse'][idx]:.4f} | D_KL: {metrics_dict['D_KL'][idx]:.4f} | RMSE: {metrics_dict['rmse'][idx]:.4f}")
    print("==========================================\n")
    
    print(f"Experiment results and publication figures successfully packaged under: {clean_run_dir.resolve()}")


def run_lorenz_attractor_experiment(config_dir="configs", save_predictions=True, epochs: int = 200):
    """
    Executes the Lorenz Attractor experiment.
    Trains Flat NS-DoT models on chaotic 3D trajectories for 3 prediction horizons (1, 5, 10)
    using a 20:80 Train:Test split (15% Train, 5% Val, 80% Test), and automatically
    plots a single publication-grade multi-panel 3D trajectory plot.
    """
    print("\n" + "="*50)
    print("RUNNING EXPERIMENT: LORENZ ATTRACTOR (Multi-Prediction Horizon)")
    print("="*50)

    # 1. Generate 3D Lorenz Attractor Data
    print("Generating 3D Lorenz attractor chaotic trajectories...")
    df = generate_lorenz_attractor(steps=10000)

    # 2. 80:20 Train:Test Chronological Split (with 70% Train, 10% Val, 20% Test)
    total_len = len(df)
    train_idx = int(0.70 * total_len)
    val_idx = int(0.80 * total_len)
    
    train_df = df.iloc[:train_idx].reset_index(drop=True)
    val_df = df.iloc[train_idx:val_idx].reset_index(drop=True)
    test_df = df.iloc[val_idx:].reset_index(drop=True)
    
    feature_length = len(df.columns)
    print(f"Data split sizes -> Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)} | Features: {feature_length}")

    preds_list = []
    obs_list = []
    metrics_list = []
    
    # 2. Setup direct target run directory
    final_exp_dir = Path("experiments") / "lorenz_attractor"
    final_exp_dir.mkdir(parents=True, exist_ok=True)
    base_run_dir = final_exp_dir / datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    base_run_dir.mkdir(parents=True, exist_ok=True)
    (base_run_dir / "3Dplots").mkdir(parents=True, exist_ok=True)
    
    for ph in [1, 5, 10]:
        print(f"\n>>> Training for Prediction Horizon (P_H) = {ph} ...")
        
        # Load and override config for this horizon
        config = load_config(config_dir)
        config.model.is_decoder_only = True
        config.model.non_stationary = True
        config.model.flat = True
        config.data.epochs = epochs
        config.data.prediction_horizon = ph

        # Instantiate Datasets and Dataloaders
        train_dataset = TimeSeriesDataset(
            train_df,
            history_length=config.data.history_length,
            prediction_horizon=config.data.prediction_horizon,
            feature_length=feature_length,
            stride=config.data.stride,
            use_temporal_encodings=False
        )
        
        val_dataset = TimeSeriesDataset(
            val_df,
            history_length=config.data.history_length,
            prediction_horizon=config.data.prediction_horizon,
            feature_length=feature_length,
            stride=config.data.stride,
            use_temporal_encodings=False
        )
        
        test_dataset = TimeSeriesDataset(
            test_df,
            history_length=config.data.history_length,
            prediction_horizon=config.data.prediction_horizon,
            feature_length=feature_length,
            stride=1,
            use_temporal_encodings=False
        )

        train_loader = DataLoader(train_dataset, batch_size=config.data.batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=config.data.batch_size, shuffle=False)
        test_loader = DataLoader(test_dataset, batch_size=config.data.batch_size, shuffle=False)

        # Compile Model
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
            use_temporal_encodings=False
        )

        # Setup ph_dir directly
        ph_dir = base_run_dir / f"ph_{ph}"
        ph_dir.mkdir(parents=True, exist_ok=True)
        (ph_dir / "plots").mkdir(parents=True, exist_ok=True)

        # Fit using Trainer
        trainer = Trainer(config, device=config.model.device)
        loss_func = DeterministicMSELoss()
        
        model, run_dir = trainer.fit(
            model, 
            train_loader, 
            val_loader=val_loader, 
            experiment_name=f"lorenz_ph{ph}", 
            loss_func=loss_func,
            custom_run_dir=ph_dir
        )

        # Unbiased Evaluation
        print(f"Executing final evaluation for P_H = {ph} ...")
        model.load_state_dict(torch.load(str(run_dir / "best_model.pt")))
        model.eval()

        test_preds = []
        test_truths = []
        
        with torch.no_grad():
            for batch in test_loader:
                src, tgt, enc_src, enc_tgt = [b.to(trainer.device) for b in batch]
                
                amp_device = "cuda" if trainer.device.type == "cuda" else "cpu"
                amp_dtype = torch.bfloat16 if (trainer.device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.bfloat16
                
                with torch.autocast(device_type=amp_device, dtype=amp_dtype, enabled=config.model.use_amp):
                    pred = model(src, enc_src)
                    
                pred_val = pred[0] if isinstance(pred, (list, tuple)) else pred
                test_preds.append(pred_val.cpu())
                test_truths.append(tgt.cpu())

        test_preds = torch.cat(test_preds, dim=0)
        test_truths = torch.cat(test_truths, dim=0)

        samples_count = test_preds.size(0)
        test_preds = test_preds.squeeze(-1).reshape(samples_count, -1, feature_length)
        test_truths = test_truths.squeeze(-1).reshape(samples_count, -1, feature_length)

        pred_step = test_preds[:, -1, :].contiguous().clone()
        truth_step = test_truths[:, -1, :].contiguous().clone()

        preds_list.append(pred_step)
        obs_list.append(truth_step)

        metrics = calculate_evaluation_metrics(pred_step, truth_step)
        metrics_list.append(metrics)
        
        # Generate and save publication 3-panel flagship panel for this horizon
        feature_names = list(df.columns)
        plot_training_loss(str(ph_dir / "metrics.csv"), str(ph_dir / "plots" / "loss_curves.pdf"))
        plot_joint_evaluation_figure(
            pred_step, 
            truth_step, 
            feature_names, 
            metrics, 
            str(ph_dir / "plots" / "prediction_line_scatter_kldiv.pdf"),
            obs_label="True"
        )
        
        if save_predictions:
            torch.save(pred_step, ph_dir / "test_preds.pt")
            torch.save(truth_step, ph_dir / "test_truths.pt")

        metrics_dict = {
            "nse": metrics["nse"].tolist(),
            "D_KL": metrics["D_KL"].tolist(),
            "rmse": metrics["rmse"].tolist(),
            "mae": metrics["mae"].tolist()
        }
        
        with open(ph_dir / "test_metrics.json", "w") as f:
            json.dump(metrics_dict, f, indent=4)

    # 7. Generate combined 3-subplot Lorenz 3D Attractor figure
    print("\nGenerating final combined Lorenz 3D multi-panel trajectory plot...")
    plot_lorenz_3d_figure(
        preds_list,
        obs_list,
        str(base_run_dir / "3Dplots" / "lorenz_trajectory.pdf"),
        metrics_list=metrics_list
    )

    print(f"\nAll multi-prediction horizon Lorenz attractor runs successfully packaged under: {base_run_dir.resolve()}")


def run_high_freq_30min_experiment(config_dir="configs", save_predictions=True, epochs: int = 200):
    """
    Executes Section 4.4 Experiment 1: High Frequency 30-minute dataset.
    Plots the entire data with 80:20 train/test split and D_KL divergence.
    Trains NS-DoT without DOY and TOD encodings, then evaluates and plots.
    """
    print("\n" + "="*50)
    print("RUNNING HIGH FREQUENCY EXPERIMENT: 30-MINUTE DATA")
    print("="*50)

    # 1. Load Configurations and override for High Freq Baseline
    config = load_config(config_dir)
    config.model.is_decoder_only = True
    config.model.non_stationary = True
    config.model.flat = True
    config.data.epochs = epochs
    config.data.early_stopping_patience = 1000
    config.data.batch_size = 256
    config.data.stride = 5
    config.data.weight_decay = 0.0001


    # Setup directories
    final_exp_dir = Path("experiments") / "high_frequency"
    final_exp_dir.mkdir(parents=True, exist_ok=True)
    base_run_dir = final_exp_dir / "30min_data"
    base_run_dir.mkdir(parents=True, exist_ok=True)
    
    clean_run_dir = base_run_dir / datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    clean_run_dir.mkdir(parents=True, exist_ok=True)
    (clean_run_dir / "plots").mkdir(parents=True, exist_ok=True)

    # 2. Read raw data file
    file_path = "data/sample/2024-06-15.pt"
    print(f"Reading high-frequency data from: {file_path}")
    hf_columns = [
        "CO2 (mmol/m^3)",
        "H2O (mmol/m^3)",
        "Temperature (C)",
        "Pressure (kPa)",
        "U (m/s)",
        "V (m/s)",
        "W (m/s)"
    ]
    data = torch.load(file_path, weights_only=False)
    df = pd.DataFrame(data['values'], columns = data['headers'])    
    df = df.iloc[18000*24:18000*25].reset_index(drop=True)
    print(f"Total points loaded: {len(df)}")

    # 3. First of all, plot entire data with 80:20 split and D_KL values
    from src.plotting import plot_high_frequency_split
    column_names_HF_latex = [
        r"$\mathrm{CO}_2$ ($\mathrm{mmol/m}^3$)",
        r"$\mathrm{H}_2\mathrm{O}$ ($\mathrm{mmol/m}^3$)",
        r"$\mathrm{Temperature}$ ($^\circ\mathrm{C}$)",
        r"$\mathrm{Pressure}$ ($\mathrm{kPa}$)",
        r"$U$ ($\mathrm{m/s}$)",
        r"$V$ ($\mathrm{m/s}$)",
        r"$W$ ($\mathrm{m/s}$)"
    ]
    split_plot_path = base_run_dir / "30min_data_split_kldiv.pdf"
    print(f"Plotting entire data split with D_KL values to: {split_plot_path}")
    plot_high_frequency_split(
        df, 
        hf_columns, 
        split_ratio=0.8, 
        save_path=str(split_plot_path),
        column_names=column_names_HF_latex,
        tick_start=0,
        ticks_every=5,
        legend_idx=2,
        legend_loc='lower right'
    )

    # 4. Train/Test Split (80% Train, 20% held-out Test)
    total_len = len(df)
    train_end_idx = int(0.80 * total_len)
    
    train_val_df = df.iloc[:train_end_idx].reset_index(drop=True)
    test_df = df.iloc[train_end_idx:].reset_index(drop=True)

    # Chronologically split training block into 70% Train, 10% Val (making 80% total)
    train_len = len(train_val_df)
    train_split_idx = int((0.70 / 0.80) * train_len)
    
    train_df = train_val_df.iloc[:train_split_idx].reset_index(drop=True)
    val_df = train_val_df.iloc[train_split_idx:].reset_index(drop=True)
    
    feature_length = len(hf_columns)
    print(f"Split sizes -> Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)} | Features: {feature_length}")

    # 5. Instantiate Datasets and Dataloaders (Strictly NO DOY and TOD temporal encodings)
    train_dataset = TimeSeriesDataset(
        train_df,
        history_length=config.data.history_length,
        prediction_horizon=config.data.prediction_horizon,
        feature_length=feature_length,
        stride=config.data.stride,
        use_temporal_encodings=True
    )
    
    val_dataset = TimeSeriesDataset(
        val_df,
        history_length=config.data.history_length,
        prediction_horizon=config.data.prediction_horizon,
        feature_length=feature_length,
        stride=1,
        use_temporal_encodings=True
    )
    
    test_dataset = TimeSeriesDataset(
        test_df,
        history_length=config.data.history_length,
        prediction_horizon=config.data.prediction_horizon,
        feature_length=feature_length,
        stride=1,
        use_temporal_encodings=True
    )

    train_loader = DataLoader(train_dataset, batch_size=config.data.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config.data.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=config.data.batch_size, shuffle=False)

    # 6. Compile Backbone NS-DoT Model
    print("Compiling Backbone flat NS-DoT model...")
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
        use_temporal_encodings=True
    )

    # 7. Fit using Trainer with MSE Loss
    trainer = Trainer(config, device=config.model.device)
    loss_func = DeterministicMSELoss()
    
    print(f"Starting training {'with AMP' if config.model.use_amp else 'without AMP (float32)'} and MSE Loss...")
    model, run_dir = trainer.fit(
        model, 
        train_loader, 
        val_loader=val_loader, 
        experiment_name="high_freq_30min", 
        loss_func=loss_func,
        custom_run_dir=clean_run_dir
    )

    # 8. Unbiased Evaluation on Held-Out Test Set
    print("\nExecuting final evaluation on held-out test set...")
    model.load_state_dict(torch.load(str(run_dir / "best_model.pt")))
    model.eval()

    test_preds = []
    test_truths = []
    
    with torch.no_grad():
        for batch in test_loader:
            src, tgt, enc_src, enc_tgt = [b.to(trainer.device) for b in batch]
            
            amp_device = "cuda" if trainer.device.type == "cuda" else "cpu"
            amp_dtype = torch.bfloat16 if (trainer.device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.bfloat16
            
            with torch.autocast(device_type=amp_device, dtype=amp_dtype, enabled=config.model.use_amp):
                pred = model(src, enc_src)
                
            pred_val = pred[0] if isinstance(pred, (list, tuple)) else pred
            test_preds.append(pred_val.cpu())
            test_truths.append(tgt.cpu())

    test_preds = torch.cat(test_preds, dim=0)
    test_truths = torch.cat(test_truths, dim=0)

    samples_count = test_preds.size(0)
    test_preds = test_preds.squeeze(-1).reshape(samples_count, -1, feature_length)
    test_truths = test_truths.squeeze(-1).reshape(samples_count, -1, feature_length)

    pred_step = test_preds[:, -1, :].contiguous().clone()
    truth_step = test_truths[:, -1, :].contiguous().clone()

    metrics = calculate_evaluation_metrics(pred_step, truth_step)
    
    if save_predictions:
        torch.save(pred_step, run_dir / "test_preds.pt")
        torch.save(truth_step, run_dir / "test_truths.pt")

    metrics_dict = {
        "nse": metrics["nse"].tolist(),
        "D_KL": metrics["D_KL"].tolist(),
        "rmse": metrics["rmse"].tolist(),
        "mae": metrics["mae"].tolist()
    }
    
    with open(run_dir / "test_metrics.json", "w") as f:
        json.dump(metrics_dict, f, indent=4)

    # 9. Generate and save plots (prediction_line_scatter_kldiv.pdf / .eps and loss_curves.pdf / .eps)
    print("Generating loss curves and prediction overlays...")
    plot_training_loss(str(run_dir / "metrics.csv"), str(run_dir / "plots" / "loss_curves.pdf"))
    plot_joint_evaluation_figure(
        pred_step, 
        truth_step, 
        column_names_HF_latex, 
        metrics, 
        str(run_dir / "plots" / "prediction_line_scatter_kldiv.pdf"),
        tick_start=24,
        ticks_every=1
    )

    print("\n==========================================")
    print("HELD-OUT TEST SET EVALUATION REPORT (30-min High Freq)")
    print("==========================================")
    for idx, name in enumerate(hf_columns):
        print(f"Feature: {name:25s} | NSE: {metrics_dict['nse'][idx]:.4f} | D_KL: {metrics_dict['D_KL'][idx]:.4f} | RMSE: {metrics_dict['rmse'][idx]:.4f}")
    print("==========================================\n")
    
    print(f"Experiment results and plots successfully saved under: {clean_run_dir.resolve()}")


def run_comparison_experiment(config_dir="configs", save_predictions=True, epochs: int = 100, models_to_run: list = None):
    """
    Trains, validates, and tests selected combinations of models on the raw dataset:
    data/sample/2021-11-30T120000_smart3-00544.data
    Saves outputs in a structured directory under experiments/comparison/<timestamp>/
    And generates a flagship multi-model comparison plot.
    """
    # All 8 available model configurations mapped by name
    all_model_configs = {
        "DoT": (True, False, False),
        "Flat_DoT": (True, False, True),
        "NS_DoT": (True, True, False),
        "Flat_NS_DoT": (True, True, True),
        "Transformer": (False, False, False),
        "Flat_Transformer": (False, False, True),
        "NS_Transformer": (False, True, False),
        "Flat_NS_Transformer": (False, True, True),
    }

    # Normalize user inputs
    name_map = {
        "dot": "DoT",
        "flat_dot": "Flat_DoT", "flat-dot": "Flat_DoT",
        "ns_dot": "NS_DoT", "ns-dot": "NS_DoT",
        "flat_ns_dot": "Flat_NS_DoT", "flat-ns-dot": "Flat_NS_DoT", "flat ns-dot": "Flat_NS_DoT", "flat ns_dot": "Flat_NS_DoT",
        "transformer": "Transformer",
        "flat_transformer": "Flat_Transformer", "flat-transformer": "Flat_Transformer",
        "ns_transformer": "NS_Transformer", "ns-transformer": "NS_Transformer",
        "flat_ns_transformer": "Flat_NS_Transformer", "flat-ns-transformer": "Flat_NS_Transformer"
    }

    # Default to the requested subset: Transformer, NS-Transformer, DoT, NS-DoT, Flat NS-DoT
    if models_to_run is None:
        models_to_run = ["Transformer", "NS_Transformer", "DoT", "NS_DoT", "Flat_NS_DoT"]
        
    resolved_models = []
    for m in models_to_run:
        m_norm = m.lower().strip()
        if m_norm in name_map:
            resolved_models.append(name_map[m_norm])
        elif m in all_model_configs:
            resolved_models.append(m)
        else:
            print(f"[WARNING] Model name '{m}' not recognized. Skipping.")
            
    if not resolved_models:
        print("[WARNING] No valid models specified. Defaulting to the 5 requested models.")
        resolved_models = ["Transformer", "NS_Transformer", "DoT", "NS_DoT", "Flat_NS_DoT"]

    # Filtered active list of model configurations
    model_configs = []
    for name in resolved_models:
        is_dec_only, non_stationary, flat = all_model_configs[name]
        model_configs.append((is_dec_only, non_stationary, flat, name))

    print("\n" + "="*50)
    print(f"RUNNING HIGH FREQUENCY EXPERIMENT: SELECTED MODELS {resolved_models}")
    print("="*50)

    # 1. Setup base directory
    final_exp_dir = Path("experiments") / "comparison"
    final_exp_dir.mkdir(parents=True, exist_ok=True)
    base_run_dir = final_exp_dir / datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    base_run_dir.mkdir(parents=True, exist_ok=True)
    
    # 2. Read raw data file
    raw_file_path = "data/sample/2021-11-30T120000_smart3-00544.data"
    print(f"Reading raw high-frequency data from: {raw_file_path}")
    
    config = load_config(config_dir)
    hf_columns = [
        "CO2 (mmol/m^3)",
        "H2O (mmol/m^3)",
        "Temperature (C)",
        "Pressure (kPa)",
        "U (m/s)",
        "V (m/s)",
        "W (m/s)"
    ]
    df = read_data_file(raw_file_path, columns=hf_columns)
    print(f"Total points loaded: {len(df)}")

    # 3. 70:10:20 Train:Val:Test Chronological Split
    total_len = len(df)
    train_idx = int(0.70 * total_len)
    val_idx = int(0.80 * total_len)
    
    train_df = df.iloc[:train_idx].reset_index(drop=True)
    val_df = df.iloc[train_idx:val_idx].reset_index(drop=True)
    test_df = df.iloc[val_idx:].reset_index(drop=True)
    
    feature_length = len(hf_columns)
    print(f"Split sizes -> Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)} | Features: {feature_length}")

    all_predictions = []
    model_names = []
    observed_truth = None
    naive_predictions = None

    for is_dec_only, non_stationary, flat, name in model_configs:
        print(f"\n" + "-"*40)
        print(f"Training Model: {name}")
        print(f"Decoder-Only: {is_dec_only} | Non-Stationary: {non_stationary} | Flat: {flat}")
        print("-"*40)
        try:

            # Setup custom configuration overrides for this specific model configuration
            m_config = load_config(config_dir)
            m_config.model.is_decoder_only = is_dec_only
            m_config.model.non_stationary = non_stationary
            m_config.model.flat = flat
            m_config.data.epochs = epochs  # Controlled by --epochs CLI arg (default 100)

            model_run_dir = base_run_dir / name
            model_run_dir.mkdir(parents=True, exist_ok=True)
            (model_run_dir / "plots").mkdir(parents=True, exist_ok=True)

            # 4. Handle Global Normalization Statistics for stationary models
            global_mean = None
            global_std = None
            global_min = None
            global_max = None
            global_max_abs = None
            normalization_method = m_config.data.normalization

            if not non_stationary:
                print(f"Calculating training stats for global normalization of stationary model {name} (method: {normalization_method})...")
                calc_cols = [c for c in train_df.columns if c not in ["DOY_frac", "TOD_frac"]]
                train_features = train_df[calc_cols].values
                global_mean = torch.tensor(train_features.mean(axis=0), dtype=torch.float32)
                global_std = torch.tensor(train_features.std(axis=0), dtype=torch.float32)
                global_min = torch.tensor(train_features.min(axis=0), dtype=torch.float32)
                global_max = torch.tensor(train_features.max(axis=0), dtype=torch.float32)
                global_max_abs = torch.maximum(torch.abs(global_min), torch.abs(global_max))

            # Instantiate Datasets and Dataloaders
            if is_dec_only:
                train_dataset = TimeSeriesDataset(
                    train_df,
                    history_length=m_config.data.history_length,
                    prediction_horizon=m_config.data.prediction_horizon,
                    feature_length=feature_length,
                    stride=m_config.data.stride,
                    use_temporal_encodings=False,
                    mean=global_mean,
                    std=global_std,
                    min_val=global_min,
                    max_val=global_max,
                    max_abs=global_max_abs,
                    normalization_method=normalization_method
                )
                val_dataset = TimeSeriesDataset(
                    val_df,
                    history_length=m_config.data.history_length,
                    prediction_horizon=m_config.data.prediction_horizon,
                    feature_length=feature_length,
                    stride=m_config.data.stride,
                    use_temporal_encodings=False,
                    mean=global_mean,
                    std=global_std,
                    min_val=global_min,
                    max_val=global_max,
                    max_abs=global_max_abs,
                    normalization_method=normalization_method
                )
                test_dataset = TimeSeriesDataset(
                    test_df,
                    history_length=m_config.data.history_length,
                    prediction_horizon=m_config.data.prediction_horizon,
                    feature_length=feature_length,
                    stride=1,
                    use_temporal_encodings=False,
                    mean=global_mean,
                    std=global_std,
                    min_val=global_min,
                    max_val=global_max,
                    max_abs=global_max_abs,
                    normalization_method=normalization_method
                )
            else:
                from src.data.dataset import Seq2SeqTimeSeriesDataset
                train_dataset = Seq2SeqTimeSeriesDataset(
                    train_df,
                    history_length=m_config.data.history_length,
                    prediction_horizon=m_config.data.prediction_horizon,
                    feature_length=feature_length,
                    stride=m_config.data.stride,
                    use_temporal_encodings=False,
                    mean=global_mean,
                    std=global_std,
                    min_val=global_min,
                    max_val=global_max,
                    max_abs=global_max_abs,
                    normalization_method=normalization_method
                )
                val_dataset = Seq2SeqTimeSeriesDataset(
                    val_df,
                    history_length=m_config.data.history_length,
                    prediction_horizon=m_config.data.prediction_horizon,
                    feature_length=feature_length,
                    stride=m_config.data.stride,
                    use_temporal_encodings=False,
                    mean=global_mean,
                    std=global_std,
                    min_val=global_min,
                    max_val=global_max,
                    max_abs=global_max_abs,
                    normalization_method=normalization_method
                )
                test_dataset = Seq2SeqTimeSeriesDataset(
                    test_df,
                    history_length=m_config.data.history_length,
                    prediction_horizon=m_config.data.prediction_horizon,
                    feature_length=feature_length,
                    stride=1,
                    use_temporal_encodings=False,
                    mean=global_mean,
                    std=global_std,
                    min_val=global_min,
                    max_val=global_max,
                    max_abs=global_max_abs,
                    normalization_method=normalization_method
                )

            train_loader = DataLoader(train_dataset, batch_size=m_config.data.batch_size, shuffle=True)
            val_loader = DataLoader(val_dataset, batch_size=m_config.data.batch_size, shuffle=False)
            test_loader = DataLoader(test_dataset, batch_size=m_config.data.batch_size, shuffle=False)

            # 5. Compile Model
            model = make_model(
                is_decoder_only=m_config.model.is_decoder_only,
                non_stationary=m_config.model.non_stationary,
                flat=m_config.model.flat,
                history_length=m_config.data.history_length,
                prediction_horizon=m_config.data.prediction_horizon,
                feature_length=feature_length,
                N=m_config.model.N,
                d_model=m_config.model.d_model,
                d_ff=m_config.model.d_ff,
                h=m_config.model.h,
                dropout=m_config.model.dropout,
                use_temporal_encodings=False,
                normalization_method=normalization_method
            )

            # 6. Fit using Trainer
            trainer = Trainer(m_config, device=m_config.model.device)
            loss_func = DeterministicMSELoss()

            model, run_dir = trainer.fit(
                model, 
                train_loader, 
                val_loader=val_loader, 
                experiment_name=name, 
                loss_func=loss_func,
                custom_run_dir=model_run_dir
            )

            # 7. Unbiased Evaluation on Held-Out Test Set
            print(f"Evaluating {name} on held-out test set...")
            model.load_state_dict(torch.load(str(run_dir / "best_model.pt")))
            model.eval()

            test_preds = []
            test_truths = []
            test_naives = []
        
            amp_device = "cuda" if trainer.device.type == "cuda" else "cpu"
            amp_dtype = torch.bfloat16 if (trainer.device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.bfloat16
 
            with torch.no_grad():
                for batch in test_loader:
                    if not is_dec_only:
                        src, tgt_input, tgt_target, src_enc_frac, tgt_input_enc_frac, tgt_target_enc_frac = [b.to(trainer.device) for b in batch]
                        import torch.nn as nn
                        base_model = model.module if isinstance(model, nn.DataParallel) else model
                        with torch.autocast(device_type=amp_device, dtype=amp_dtype, enabled=m_config.model.use_amp):
                            if m_config.model.non_stationary:
                                pred = base_model.predict(src, src_enc_frac=src_enc_frac, prediction_horizon=m_config.data.prediction_horizon)
                            else:
                                pred = base_model.predict(src, prediction_horizon=m_config.data.prediction_horizon)
                        target_val = tgt_target
                        if m_config.model.flat:
                            target_val = tgt_target.squeeze(-1).reshape(tgt_target.size(0), -1, feature_length)
                        test_preds.append(pred.cpu())
                        test_truths.append(target_val.cpu())
                        test_naives.append(src[:, -1, :].cpu())
                    else:
                        src, tgt, enc_src, enc_tgt = [b.to(trainer.device) for b in batch]
                        with torch.autocast(device_type=amp_device, dtype=amp_dtype, enabled=m_config.model.use_amp):
                            pred = model(src, enc_src)
                        pred_val = pred[0] if isinstance(pred, (list, tuple)) else pred
                        test_preds.append(pred_val.cpu())
                        test_truths.append(tgt.cpu())
                        test_naives.append(src[:, -1, :].cpu())
 
            test_preds = torch.cat(test_preds, dim=0)
            test_truths = torch.cat(test_truths, dim=0)
            test_naives = torch.cat(test_naives, dim=0)

            if is_dec_only:
                samples_count = test_preds.size(0)
                test_preds = test_preds.squeeze(-1).reshape(samples_count, -1, feature_length)
                test_truths = test_truths.squeeze(-1).reshape(samples_count, -1, feature_length)

            pred_step = test_preds[:, -1, :].contiguous().clone()
            truth_step = test_truths[:, -1, :].contiguous().clone()

            # De-normalize if global normalization was active for stationary configuration
            if not non_stationary:
                print(f"Restoring training statistics for stationary predictions of {name}...")
                has_stats = False
                stats = None
                if normalization_method == "max-min" and global_min is not None:
                    stats = (global_min.cpu(), global_max.cpu())
                    has_stats = True
                elif normalization_method == "max-abs" and global_max_abs is not None:
                    stats = (global_max_abs.cpu(), 0.0)
                    has_stats = True
                elif normalization_method == "mean" and global_mean is not None:
                    stats = (global_mean.cpu(), global_std.cpu())
                    has_stats = True

                if has_stats:
                    pred_step = denormalize_data(pred_step, method=normalization_method, stats=stats)
                    truth_step = denormalize_data(truth_step, method=normalization_method, stats=stats)
                    test_naives = denormalize_data(test_naives, method=normalization_method, stats=stats)

            if naive_predictions is None:
                naive_predictions = test_naives

            # Save individual predictions
            if save_predictions:
                torch.save(pred_step, run_dir / "test_preds.pt")
                torch.save(truth_step, run_dir / "test_truths.pt")

            metrics = calculate_evaluation_metrics(pred_step, truth_step)
        
            metrics_dict = {
                "nse": metrics["nse"].tolist(),
                "D_KL": metrics["D_KL"].tolist(),
                "rmse": metrics["rmse"].tolist(),
                "mae": metrics["mae"].tolist()
            }
        
            with open(run_dir / "test_metrics.json", "w") as f:
                json.dump(metrics_dict, f, indent=4)

            # Plot loss curves
            plot_training_loss(str(run_dir / "metrics.csv"), str(run_dir / "plots" / "loss_curves.pdf"))

            # Save variables for the combined comparison plot
            all_predictions.append(pred_step)
            model_names.append(name.replace("_", " "))  # Use nice names like "Flat NS-DoT" instead of "Flat_NS_DoT"
            if observed_truth is None:
                observed_truth = truth_step

        except Exception as model_err:
            print(f"\n[SKIPPED] Model '{name}' failed with error: {model_err}")
            print(f"          This model will be excluded from the comparison plot.")
            continue

    # 8. Generate and save flagship multi-model comparison plot
    comparison_plot_dir = base_run_dir / "comparison_plot"
    comparison_plot_dir.mkdir(parents=True, exist_ok=True)
    comparison_plot_path = comparison_plot_dir / "multimodel_comparison.pdf"
    
    print("\n" + "="*50)
    print("GENERATING FLAGSHIP MULTI-MODEL COMPARISON PLOT...")
    print("="*50)
    
    column_names_HF_latex = [
        r"$\mathrm{CO}_2$ ($\mathrm{mmol/m}^3$)",
        r"$\mathrm{H}_2\mathrm{O}$ ($\mathrm{mmol/m}^3$)",
        r"$\mathrm{Temperature}$ ($^\circ\mathrm{C}$)",
        r"$\mathrm{Pressure}$ ($\mathrm{kPa}$)",
        r"$U$ ($\mathrm{m/s}$)",
        r"$V$ ($\mathrm{m/s}$)",
        r"$W$ ($\mathrm{m/s}$)"
    ]

    plot_multimodel_comparison_figure(
        observed_truth,
        all_predictions,
        model_names,
        column_names_HF_latex,
        save_path=str(comparison_plot_path),
        tick_start=24,
        ticks_every=1
    )

    # 8.5. Calculate metrics for all models (including Naive) and save to structured CSV
    import pandas as pd
    
    # Raw feature column names
    raw_col_names = [
        "CO2 (mmol/m^3)",
        "H2O (mmol/m^3)",
        "Temperature (C)",
        "Pressure (kPa)",
        "U (m/s)",
        "V (m/s)",
        "W (m/s)"
    ]
    
    csv_rows = []
    
    # Calculate for each trained model
    for name_idx, name in enumerate(model_names):
        pred_tensor = all_predictions[name_idx]
        metrics = calculate_evaluation_metrics(pred_tensor, observed_truth)
        
        for metric_name in ["rmse", "nse", "D_KL"]:
            row_dict = {
                "Model": name,
                "Metric": metric_name.upper() if metric_name != "D_KL" else "D_KL"
            }
            metric_vals = metrics[metric_name]
            for col_idx, col_name in enumerate(raw_col_names):
                row_dict[col_name] = float(metric_vals[col_idx])
            csv_rows.append(row_dict)
            
    # Calculate for Naive
    if naive_predictions is not None:
        metrics = calculate_evaluation_metrics(naive_predictions, observed_truth)
        for metric_name in ["rmse", "nse", "D_KL"]:
            row_dict = {
                "Model": "Naive",
                "Metric": metric_name.upper() if metric_name != "D_KL" else "D_KL"
            }
            metric_vals = metrics[metric_name]
            for col_idx, col_name in enumerate(raw_col_names):
                row_dict[col_name] = float(metric_vals[col_idx])
            csv_rows.append(row_dict)
            
    metrics_df = pd.DataFrame(csv_rows)
    csv_save_path = base_run_dir / "model_metrics_comparison.csv"
    metrics_df.to_csv(csv_save_path, index=False)
    print(f"\nCreated and saved beautifully structured model comparison metrics table to: {csv_save_path}")
    
    print(f"\nAll 8 model runs and the comparison plot successfully saved under: {base_run_dir.resolve()}")


def run_error_analysis_experiment(config_dir="configs", save_predictions=True, epochs: int = 200):
    """
    Executes Section 4.6 Experiment: HL vs PH Error Analysis on 30-minute high-frequency dataset.
    Trains Flat NS-DoT models under varying History Lengths and Prediction Horizons,
    evaluating RMSE, D_KL, and NSE metrics.
    """
    print("\n" + "="*50)
    print("RUNNING ERROR ANALYSIS EXPERIMENT: HL vs PH")
    print("="*50)

    # 1. Setup base directory
    final_exp_dir = Path("experiments") / "hl_vs_ph"
    final_exp_dir.mkdir(parents=True, exist_ok=True)
    base_run_dir = final_exp_dir / datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    base_run_dir.mkdir(parents=True, exist_ok=True)

    # 2. Read raw data file
    raw_file_path = "data/sample/2021-11-30T120000_smart3-00544.data"
    print(f"Reading raw high-frequency data from: {raw_file_path}")
    hf_columns = [
        "CO2 (mmol/m^3)",
        "H2O (mmol/m^3)",
        "Temperature (C)",
        "Pressure (kPa)",
        "U (m/s)",
        "V (m/s)",
        "W (m/s)"
    ]
    df = read_data_file(raw_file_path, columns=hf_columns)
    print(f"Total points loaded: {len(df)}")

    # 3. 80:20 Train/Test split, then 70:10 inside Train/Val
    total_len = len(df)
    train_end_idx = int(0.80 * total_len)
    train_val_df = df.iloc[:train_end_idx].reset_index(drop=True)
    test_df = df.iloc[train_end_idx:].reset_index(drop=True)

    train_len = len(train_val_df)
    train_split_idx = int((0.70 / 0.80) * train_len)
    train_df = train_val_df.iloc[:train_split_idx].reset_index(drop=True)
    val_df = train_val_df.iloc[train_split_idx:].reset_index(drop=True)

    feature_length = len(hf_columns)
    print(f"Split sizes -> Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)} | Features: {feature_length}")

    # Set up experimental grid parameters
    HL = [5, 10, 20, 30, 50]
    PH = [5, 10, 20, 30, 50]

    # Save quantitative matrix of shape [len(PH), len(HL), num_features, 4]
    # where the last dimension holds: [RMSE, D_KL, NSE, MAE]
    comparison_matrix = torch.zeros(len(PH), len(HL), feature_length, 4)

    # 4. Nested loops over PH and HL
    for i, ph in enumerate(PH):
        for j, hl in enumerate(HL):
            run_name = f"HL_{hl}_PH_{ph}"
            print(f"\nTraining Flat NS-DoT with context History Length = {hl} and Prediction Horizon = {ph}...")
            
            # Setup specific folder
            ph_hl_dir = base_run_dir / run_name
            ph_hl_dir.mkdir(parents=True, exist_ok=True)

            config = load_config(config_dir)
            config.model.is_decoder_only = True
            config.model.non_stationary = True
            config.model.flat = True
            config.data.epochs = epochs
            config.data.history_length = hl
            config.data.prediction_horizon = ph

            # Build Dataset loaders
            train_dataset = TimeSeriesDataset(
                train_df,
                history_length=hl,
                prediction_horizon=ph,
                feature_length=feature_length,
                stride=config.data.stride,
                use_temporal_encodings=False
            )
            val_dataset = TimeSeriesDataset(
                val_df,
                history_length=hl,
                prediction_horizon=ph,
                feature_length=feature_length,
                stride=config.data.stride,
                use_temporal_encodings=False
            )
            test_dataset = TimeSeriesDataset(
                test_df,
                history_length=hl,
                prediction_horizon=ph,
                feature_length=feature_length,
                stride=1,
                use_temporal_encodings=False
            )

            train_loader = DataLoader(train_dataset, batch_size=config.data.batch_size, shuffle=True)
            val_loader = DataLoader(val_dataset, batch_size=config.data.batch_size, shuffle=False)
            test_loader = DataLoader(test_dataset, batch_size=config.data.batch_size, shuffle=False)

            # Compile model backbone
            model = make_model(
                is_decoder_only=True,
                non_stationary=True,
                flat=True,
                history_length=hl,
                prediction_horizon=ph,
                feature_length=feature_length,
                N=config.model.N,
                d_model=config.model.d_model,
                d_ff=config.model.d_ff,
                h=config.model.h,
                dropout=config.model.dropout,
                use_temporal_encodings=False
            )

            # Fit using Trainer
            trainer = Trainer(config, device=config.model.device)
            loss_func = DeterministicMSELoss()

            model, run_dir = trainer.fit(
                model,
                train_loader,
                val_loader=val_loader,
                experiment_name=run_name,
                loss_func=loss_func,
                custom_run_dir=ph_hl_dir
            )

            # Evaluate on held-out test set
            print(f"Evaluating {run_name} on held-out test set...")
            model.load_state_dict(torch.load(str(run_dir / "best_model.pt")))
            model.eval()

            test_preds = []
            test_truths = []

            with torch.no_grad():
                for batch in test_loader:
                    src, tgt, enc_src, enc_tgt = [b.to(trainer.device) for b in batch]
                    amp_device = "cuda" if trainer.device.type == "cuda" else "cpu"
                    amp_dtype = torch.bfloat16 if (trainer.device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.bfloat16

                    with torch.autocast(device_type=amp_device, dtype=amp_dtype, enabled=config.model.use_amp):
                        pred = model(src, enc_src)
                    
                    pred_val = pred[0] if isinstance(pred, (list, tuple)) else pred
                    test_preds.append(pred_val.cpu())
                    test_truths.append(tgt.cpu())

            test_preds = torch.cat(test_preds, dim=0)
            test_truths = torch.cat(test_truths, dim=0)

            # Squeeze sequence dimensions to get shape [Samples, SeqLen, features]
            samples_count = test_preds.size(0)
            test_preds = test_preds.squeeze(-1).reshape(samples_count, -1, feature_length)
            test_truths = test_truths.squeeze(-1).reshape(samples_count, -1, feature_length)

            pred_step = test_preds[:, -1, :].contiguous().clone()
            truth_step = test_truths[:, -1, :].contiguous().clone()

            if save_predictions:
                torch.save(pred_step, run_dir / "test_preds.pt")
                torch.save(truth_step, run_dir / "test_truths.pt")

            metrics = calculate_evaluation_metrics(pred_step, truth_step)

            # Store metrics: [RMSE, D_KL, NSE, MAE]
            for f_idx in range(feature_length):
                comparison_matrix[i, j, f_idx, 0] = float(metrics["rmse"][f_idx])
                comparison_matrix[i, j, f_idx, 1] = float(metrics["D_KL"][f_idx])
                comparison_matrix[i, j, f_idx, 2] = float(metrics["nse"][f_idx])
                comparison_matrix[i, j, f_idx, 3] = float(metrics["mae"][f_idx])

            metrics_dict = {
                "nse": metrics["nse"].tolist(),
                "D_KL": metrics["D_KL"].tolist(),
                "rmse": metrics["rmse"].tolist(),
                "mae": metrics["mae"].tolist()
            }
            with open(run_dir / "test_metrics.json", "w") as f:
                json.dump(metrics_dict, f, indent=4)

    # 5. Save the final comparisons tensor
    comparison_saveloc = base_run_dir / "comparison_matrix.pt"
    torch.save(comparison_matrix, comparison_saveloc)
    print(f"\nSuccess! Saved quantitative comparison matrix to: {comparison_saveloc}")

    # 6. Plot matrix comparison plots using custom plotting
    from src.plotting import plot_error_analysis_heatmaps
    plots_dir = base_run_dir / "error_comparison_plot"
    plots_dir.mkdir(parents=True, exist_ok=True)
    
    column_names_HF_latex = [
        r"$\mathrm{CO}_2$ ($\mathrm{mmol/m}^3$)",
        r"$\mathrm{H}_2\mathrm{O}$ ($\mathrm{mmol/m}^3$)",
        r"$\mathrm{Temperature}$ ($^\circ\mathrm{C}$)",
        r"$\mathrm{Pressure}$ ($\mathrm{kPa}$)",
        r"$U$ ($\mathrm{m/s}$)",
        r"$V$ ($\mathrm{m/s}$)",
        r"$W$ ($\mathrm{m/s}$)"
    ]

    plot_error_analysis_heatmaps(
        comparison_matrix,
        HL,
        PH,
        column_names_HF_latex,
        str(plots_dir)
    )
    print(f"Error analysis grid heatmaps saved successfully under: {plots_dir}")


def run_uncertainty_analysis_experiment(config_dir="configs", save_predictions=True, epochs: int = 200):
    """
    Executes final Uncertainty Analysis Experiment: 30-minute High-Frequency dataset.
    Trains Flat NS-DoT model with Probabilistic Gaussian NLL Loss, evaluates predictions,
    and plots evaluation curves with shaded 1-sigma uncertainty bands at high transparency (alpha=0.25).
    """
    print("\n" + "="*50)
    print("RUNNING EXPERIMENT: PROBABILISTIC UNCERTAINTY ANALYSIS")
    print("="*50)

    # 1. Load configurations
    config = load_config(config_dir)
    config.model.is_decoder_only = True
    config.model.non_stationary = True
    config.model.flat = True
    config.data.epochs = epochs

    # Setup specific folders
    final_exp_dir = Path("experiments") / "uncertainty_analysis"
    final_exp_dir.mkdir(parents=True, exist_ok=True)
    clean_run_dir = final_exp_dir / datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    clean_run_dir.mkdir(parents=True, exist_ok=True)
    (clean_run_dir / "plots").mkdir(parents=True, exist_ok=True)

    # 2. Read raw high frequency data
    raw_file_path = "data/sample/2021-11-30T120000_smart3-00544.data"
    print(f"Reading raw high-frequency data from: {raw_file_path}")
    hf_columns = [
        "CO2 (mmol/m^3)",
        "H2O (mmol/m^3)",
        "Temperature (C)",
        "Pressure (kPa)",
        "U (m/s)",
        "V (m/s)",
        "W (m/s)"
    ]
    df = read_data_file(raw_file_path, columns=hf_columns)
    print(f"Total points loaded: {len(df)}")

    # 3. 80:20 Train/Test split, and 70:10 Train/Val chronological partitioning
    total_len = len(df)
    train_end_idx = int(0.80 * total_len)
    train_val_df = df.iloc[:train_end_idx].reset_index(drop=True)
    test_df = df.iloc[train_end_idx:].reset_index(drop=True)

    train_len = len(train_val_df)
    train_split_idx = int((0.70 / 0.80) * train_len)
    train_df = train_val_df.iloc[:train_split_idx].reset_index(drop=True)
    val_df = train_val_df.iloc[train_split_idx:].reset_index(drop=True)

    feature_length = len(hf_columns)
    print(f"Split sizes -> Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)} | Features: {feature_length}")

    # 4. Instantiate Datasets and Dataloaders (with NO temporal fractional coords)
    train_dataset = TimeSeriesDataset(
        train_df,
        history_length=config.data.history_length,
        prediction_horizon=config.data.prediction_horizon,
        feature_length=feature_length,
        stride=config.data.stride,
        use_temporal_encodings=False
    )
    val_dataset = TimeSeriesDataset(
        val_df,
        history_length=config.data.history_length,
        prediction_horizon=config.data.prediction_horizon,
        feature_length=feature_length,
        stride=config.data.stride,
        use_temporal_encodings=False
    )
    test_dataset = TimeSeriesDataset(
        test_df,
        history_length=config.data.history_length,
        prediction_horizon=config.data.prediction_horizon,
        feature_length=feature_length,
        stride=1,
        use_temporal_encodings=False
    )

    train_loader = DataLoader(train_dataset, batch_size=config.data.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config.data.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=config.data.batch_size, shuffle=False)

    # 5. Compile Flat NS-DoT Model
    print("Compiling Flat NS-DoT model backbone...")
    model = make_model(
        is_decoder_only=True,
        non_stationary=True,
        flat=True,
        history_length=config.data.history_length,
        prediction_horizon=config.data.prediction_horizon,
        feature_length=feature_length,
        N=config.model.N,
        d_model=config.model.d_model,
        d_ff=config.model.d_ff,
        h=config.model.h,
        dropout=config.model.dropout,
        use_temporal_encodings=False
    )

    # 6. Fit using Trainer with Probabilistic Gaussian NLL Loss
    trainer = Trainer(config, device=config.model.device)
    loss_func = ProbabilisticGaussianNLLLoss()

    print("Starting probabilistic training with Automatic Mixed Precision (AMP) and Gaussian NLL Loss...")
    model, run_dir = trainer.fit(
        model,
        train_loader,
        val_loader=val_loader,
        experiment_name="uncertainty_analysis",
        loss_func=loss_func,
        custom_run_dir=clean_run_dir
    )

    # 7. Unbiased Evaluation on Held-Out Test Set
    print("\nExecuting final probabilistic evaluation on held-out test set...")
    model.load_state_dict(torch.load(str(run_dir / "best_model.pt")))
    model.eval()

    test_means = []
    test_stds = []
    test_truths = []

    with torch.no_grad():
        for batch in test_loader:
            src, tgt, enc_src, enc_tgt = [b.to(trainer.device) for b in batch]
            amp_device = "cuda" if trainer.device.type == "cuda" else "cpu"
            amp_dtype = torch.bfloat16 if (trainer.device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.bfloat16

            with torch.autocast(device_type=amp_device, dtype=amp_dtype, enabled=config.model.use_amp):
                # Returns [mean, variance] under probabilistic non-stationary configurations
                pred = model(src, enc_src)
                
            pred_mean = pred[0]
            pred_var = pred[1]
            pred_std = torch.sqrt(torch.clamp(pred_var, min=1e-8))

            test_means.append(pred_mean.cpu())
            test_stds.append(pred_std.cpu())
            test_truths.append(tgt.cpu())

    test_means = torch.cat(test_means, dim=0)
    test_stds = torch.cat(test_stds, dim=0)
    test_truths = torch.cat(test_truths, dim=0)

    # Squeeze sequence dimensions to get shape [Samples, SeqLen, features]
    samples_count = test_truths.size(0)
    test_means = test_means.squeeze(-1).reshape(samples_count, -1, feature_length)
    test_stds = test_stds.squeeze(-1).reshape(samples_count, -1, feature_length)
    test_truths = test_truths.squeeze(-1).reshape(samples_count, -1, feature_length)

    pred_mean_step = test_means[:, -1, :].contiguous().clone()
    pred_std_step = test_stds[:, -1, :].contiguous().clone()
    truth_step = test_truths[:, -1, :].contiguous().clone()

    if save_predictions:
        torch.save(pred_mean_step, run_dir / "test_preds_mean.pt")
        torch.save(pred_std_step, run_dir / "test_preds_std.pt")
        torch.save(truth_step, run_dir / "test_truths.pt")

    metrics = calculate_evaluation_metrics(pred_mean_step, truth_step)

    metrics_dict = {
        "nse": metrics["nse"].tolist(),
        "D_KL": metrics["D_KL"].tolist(),
        "rmse": metrics["rmse"].tolist(),
        "mae": metrics["mae"].tolist()
    }
    with open(run_dir / "test_metrics.json", "w") as f:
        json.dump(metrics_dict, f, indent=4)

    # 8. Plot loss curves and flagship probabilistic panels with shaded +-1 sigma uncertainty bands
    print("Generating loss curves and publication probabilistic figures with +-1 sigma shaded uncertainty bands...")
    plot_training_loss(str(run_dir / "metrics.csv"), str(run_dir / "plots" / "loss_curves.pdf"))
    
    column_names_HF_latex = [
        r"$\mathrm{CO}_2$ ($\mathrm{mmol/m}^3$)",
        r"$\mathrm{H}_2\mathrm{O}$ ($\mathrm{mmol/m}^3$)",
        r"$\mathrm{Temperature}$ ($^\circ\mathrm{C}$)",
        r"$\mathrm{Pressure}$ ($\mathrm{kPa}$)",
        r"$U$ ($\mathrm{m/s}$)",
        r"$V$ ($\mathrm{m/s}$)",
        r"$W$ ($\mathrm{m/s}$)"
    ]

    plot_joint_evaluation_figure(
        pred_mean_step,
        truth_step,
        column_names_HF_latex,
        metrics,
        save_path=str(run_dir / "plots" / "probabilistic_evaluation_kldiv.pdf"),
        tick_start=24,
        ticks_every=1,
        pred_std=pred_std_step
    )

    print("\n==========================================")
    print("PROBABILISTIC TEST SET EVALUATION REPORT (Uncertainty Analysis)")
    print("==========================================")
    for idx, name in enumerate(hf_columns):
        print(f"Feature: {name:25s} | NSE: {metrics_dict['nse'][idx]:.4f} | D_KL: {metrics_dict['D_KL'][idx]:.4f} | RMSE: {metrics_dict['rmse'][idx]:.4f}")
    print("==========================================\n")
    
    print(f"Experiment results and plots successfully saved under: {clean_run_dir.resolve()}")


def run_pretrained_evaluation_experiment(config_dir="configs", save_predictions=True):
    """
    Executes Pretrained Model Zero-Inference Annual Evaluation:
    - Loads pretraining parameters from weights/HF_2023/pretrain_config.json dynamically.
    - Loads checkpoints from weights/HF_2023/best_checkpoint.pt.
    - Runs zero-inference predictions on processed monthly files in data/processed/HF_2024_eval/.
    - Saves output predictions and ground truth inside experiments/HF_pretrained/inference/.
    - Generates flagship joint overlay PDF/EPS for 2024-06-15.pt inside experiments/HF_pretrained/plots/.
    - Computes and plots comparative publication bar charts of RMSE, NSE, and D_KL across the year.
    """
    print("\n" + "="*50)
    print("RUNNING EXPERIMENT: PRETRAINED MODEL ANNUAL EVALUATION")
    print("="*50)

    # 1. Resolve Pretraining Configurations dynamically
    pretrain_config_path = Path("weights") / "HF_2023" / "pretrain_config.json"
    if not pretrain_config_path.exists():
        raise FileNotFoundError(f"Missing pretrained model configuration at: {pretrain_config_path.resolve()}")
        
    with open(pretrain_config_path, "r") as f:
        pretrain_meta = json.load(f)
        
    is_dec_only = pretrain_meta["is_decoder_only"]
    non_stationary = pretrain_meta["non_stationary"]
    flat = pretrain_meta["flat"]
    hl = pretrain_meta["history_length"]
    ph = pretrain_meta["prediction_horizon"]
    feature_length = pretrain_meta["feature_length"]
    use_temporal = pretrain_meta["use_temporal_encodings"]

    # 2. Setup directories
    base_dir = Path("experiments") / "HF_pretrained"
    inference_dir = base_dir / "inference"
    plots_dir = base_dir / "plots"
    inference_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    # Find pt files inside data/processed/HF_2024_eval/
    search_dir = Path("data/processed/HF_2024_eval")
    if not search_dir.exists():
        search_dir.mkdir(parents=True, exist_ok=True)
        print(f"Created data directory at: {search_dir.resolve()}")
        print("Please place your 1-day processed training files (e.g. 2024-06-15.pt) inside that folder.")
        return
        
    pt_files = sorted(glob.glob(str(search_dir / "*.pt")))
    if not pt_files:
        print(f"Error: No processed monthly evaluation .pt files found in {search_dir.resolve()}")
        return

    # 3. Compile Model and Load Pretrained Weights
    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu"))
    print(f"Compiling Model Backbone based on dynamic pretrain configuration...")
    
    config = load_config(config_dir)
    model = make_model(
        is_decoder_only=is_dec_only,
        non_stationary=non_stationary,
        flat=flat,
        history_length=hl,
        prediction_horizon=ph,
        feature_length=feature_length,
        N=config.model.N,
        d_model=pretrain_meta["d_model"],
        d_ff=pretrain_meta["d_ff"],
        h=pretrain_meta["h"],
        dropout=0.0,  # Turn off dropout during zero-inference evaluation
        use_temporal_encodings=use_temporal
    )
    
    ckpt_path = Path("weights") / "HF_2023" / "best_checkpoint.pt"
    if not ckpt_path.exists():
        # Fallback to latest state_dict tracker if best_checkpoint is absent
        ckpt_path = Path("weights") / "HF_2023" / "latest_checkpoint.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError("No pretrained weight checkpoint found under weights/HF_2023/")
            
        print(f"Loading latest weights state dict from: {ckpt_path}")
        checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint['state_dict'])
    else:
        print(f"Loading best weights checkpoint from: {ckpt_path}")
        model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False))
        
    model.to(device)
    model.eval()

    # 4. Out-of-sample evaluation loops across all monthly files
    months_list = []
    rmse_list = []
    nse_list = []
    kl_list = []
    
    column_names_HF_latex = [
        r"$\mathrm{CO}_2$ ($\mathrm{mmol/m}^3$)",
        r"$\mathrm{H}_2\mathrm{O}$ ($\mathrm{mmol/m}^3$)",
        r"$\mathrm{Temperature}$ ($^\circ\mathrm{C}$)",
        r"$\mathrm{Pressure}$ ($\mathrm{kPa}$)",
        r"$U$ ($\mathrm{m/s}$)",
        r"$V$ ($\mathrm{m/s}$)",
        r"$W$ ($\mathrm{m/s}$)"
    ]

    for pt_file in pt_files:
        file_name = Path(pt_file).name
        month_str = file_name.split(".")[0]
        print(f"Running zero-inference evaluation on: {file_name}...")

        # Load file
        data = torch.load(pt_file, weights_only=False)
        values = data['values'].cpu().numpy() if isinstance(data['values'], torch.Tensor) else data['values']
        df_eval = pd.DataFrame(values, columns=data['headers'])
        
        # Instantiate dataset and loader
        dataset = TimeSeriesDataset(
            df_eval,
            history_length=hl,
            prediction_horizon=ph,
            feature_length=feature_length,
            stride=1,
        )
        # Safe, portable num_workers (min of 8 or 1/2 of physical CPU cores)
        num_workers = min(8, (os.cpu_count() or 2) // 2)
        # 4x larger batch size for inference to speed up evaluation
        eval_batch_size = config.data.batch_size * 4
        loader = DataLoader(
            dataset,
            batch_size=eval_batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True
        )

        eval_preds = []
        eval_stds = []
        eval_truths = []

        with torch.no_grad():
            for batch in loader:
                src, tgt, src_enc_frac, tgt_enc_frac = [b.to(device) for b in batch]
                amp_device = "cuda" if device.type == "cuda" else "cpu"
                amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.bfloat16

                with torch.autocast(device_type=amp_device, dtype=amp_dtype, enabled=config.model.use_amp):
                    pred = model(src, src_enc_frac)
                
                pred_val = pred[0] if isinstance(pred, (list, tuple)) else pred
                eval_preds.append(pred_val.cpu())
                eval_truths.append(tgt.cpu())
                
                if isinstance(pred, (list, tuple)) and len(pred) > 1:
                    # pred[1] is unnormalized variance. Take square root to get std dev
                    pred_std_val = torch.sqrt(torch.clamp(pred[1], min=1e-8))
                    eval_stds.append(pred_std_val.cpu())

        eval_preds = torch.cat(eval_preds, dim=0)
        eval_truths = torch.cat(eval_truths, dim=0)

        # Squeeze sequence dimensions
        samples_count = eval_preds.size(0)
        eval_preds = eval_preds.squeeze(-1).reshape(samples_count, -1, feature_length)
        eval_truths = eval_truths.squeeze(-1).reshape(samples_count, -1, feature_length)

        pred_step = eval_preds[:, -1, :].contiguous().clone()
        truth_step = eval_truths[:, -1, :].contiguous().clone()

        # Save raw predictions
        inference_save_path = inference_dir / f"{month_str}_inference.pt"
        torch.save({'Predictions': pred_step, 'Truth': truth_step}, inference_save_path)

        # Calculate metrics
        metrics = calculate_evaluation_metrics(pred_step, truth_step, bins=100)
        
        # Log average metrics across all features
        avg_rmse = float(np.mean(metrics["rmse"]))
        avg_nse = float(np.mean(metrics["nse"]))
        avg_kl = float(np.mean(metrics["D_KL"]))

        months_list.append(month_str)
        rmse_list.append(metrics["rmse"])
        nse_list.append(metrics["nse"])
        kl_list.append(metrics["D_KL"])

        # Flagship plot for 2024-06-15
        if month_str == "2024-06-15":
            flagship_plot_path = plots_dir / "prediction_line_scatter_kldiv.pdf"
            print(f"Exporting flagship evaluation overlays for 2024-06-15.pt to: {flagship_plot_path}")
            
            # Retrieve standard deviations if probabilistic variance was returned
            pred_std = None
            if len(eval_stds) > 0:
                eval_stds_cat = torch.cat(eval_stds, dim=0)
                pred_std_full = eval_stds_cat.squeeze(-1).reshape(samples_count, -1, feature_length)
                pred_std = pred_std_full[:, -1, :].contiguous().clone()

            plot_joint_evaluation_figure(
                pred_step,
                truth_step,
                column_names_HF_latex,
                metrics,
                save_path=str(flagship_plot_path),
                bins=100,
                tick_start=24,
                ticks_every=1,
                pred_std=None
            )

            # Intra-day bucket analysis
            num_buckets = 24  # Customize the number of buckets here
            print(f"Generating intra-day metric comparative bar charts for {month_str} with {num_buckets} buckets...")
            bucket_labels = []
            bucket_rmse = []
            bucket_nse = []
            bucket_kl = []
            
            bucket_size = len(pred_step) // num_buckets
            
            for h in range(num_buckets):
                start_idx = h * bucket_size
                # Let the last bucket consume any small remainder
                end_idx = (h + 1) * bucket_size if h < num_buckets - 1 else len(pred_step)
                
                pred_bucket = pred_step[start_idx:end_idx]
                truth_bucket = truth_step[start_idx:end_idx]
                
                if num_buckets == 24:
                    bucket_labels.append(str(h))
                else:
                    bucket_labels.append(f"B{h+1}")
                
                bucket_metrics = calculate_evaluation_metrics(pred_bucket, truth_bucket, bins=100)
                bucket_rmse.append(bucket_metrics["rmse"])
                bucket_nse.append(bucket_metrics["nse"])
                bucket_kl.append(bucket_metrics["D_KL"])
                
            bucket_plot_path = plots_dir / f"{month_str}_{num_buckets}buckets_metrics_comparison.pdf"
            from src.plotting import plot_annual_metric_comparison
            plot_annual_metric_comparison(
                months_list=bucket_labels,
                rmse_list=bucket_rmse,
                nse_list=bucket_nse,
                kl_list=bucket_kl,
                save_path=str(bucket_plot_path),
                column_names=column_names_HF_latex
            )
            print(f"Bucket metric comparison for {month_str} saved to: {bucket_plot_path}")

        print(f"  Finished {file_name} | Avg RMSE: {avg_rmse:.4f} | Avg NSE: {avg_nse:.4f} | Avg D_KL: {avg_kl:.4f}")
        del dataset, loader, df_eval, data
        gc.collect()

    # 5. Plot comparative horizontal bar charts of error metrics across the evaluation year
    print("\nGenerating annual metric comparative bar charts...")
    annual_plot_path = plots_dir / "annual_metrics_comparison.pdf"
    
    from src.plotting import plot_annual_metric_comparison
    plot_annual_metric_comparison(
        months_list,
        rmse_list,
        nse_list,
        kl_list,
        str(annual_plot_path),
        column_names=column_names_HF_latex
    )
    
    print("\n==========================================")
    print("ANNUAL PRETRAINED ZERO-INFERENCE EVALUATION REPORT")
    print("==========================================")
    for i, m_str in enumerate(months_list):
        print(f"Month: {m_str:12s} | Avg RMSE: {np.mean(rmse_list[i]):.4f} | Avg NSE: {np.mean(nse_list[i]):.4f} | Avg D_KL: {np.mean(kl_list[i]):.4f}")
    print("==========================================\n")
    print(f"Inference outputs and annual charts successfully saved under: {base_dir.resolve()}")


def run_exploratory_analysis(
    data_path: str = "data/sample/2024-06-15.pt",
    scatter_bins: int = 100,
    mi_max_lag: int = 100,
    mi_bins: int = 100,
    mi_x_tick_scaling: float = 10.0,
    column_names: list = None,
    save_dir: str = "experiments/exploratory_plots",
):
    """
    Generates publication-grade exploratory analysis figures for any processed .pt dataset:
      1. 7x7 Pairwise Scatter & Histogram Matrix
      2. 7x7 Lagged Mutual Information Grid

    Args:
        data_path:          Path to a .pt file produced by the data pipeline.
        scatter_bins:       Number of histogram bins on the scatter matrix diagonal.
        mi_max_lag:         Number of lag steps for the MI grid.
        mi_bins:            Number of bins for the joint MI histogram.
        mi_x_tick_scaling:  Divides lag index to convert to physical time (e.g. 10 for 10 Hz data).
        column_names:       Optional list of display labels (LaTeX ok). Auto-detected from file headers if None.
        save_dir:           Directory where PDF/EPS output figures are written.
    """
    import pandas as pd
    print("\n" + "="*60)
    print("RUNNING EXPERIMENT: EXPLORATORY ANALYSIS")
    print("="*60)

    pt_file = Path(data_path)
    if not pt_file.exists():
        raise FileNotFoundError(f"Processed data file not found: {pt_file.resolve()}")

    print(f"Loading processed data from: {pt_file}")
    data = torch.load(str(pt_file), map_location="cpu", weights_only=False)
    values  = data["values"].numpy() if isinstance(data["values"], torch.Tensor) else data["values"]
    headers = list(data["headers"])

    # Strip temporal encoding columns — keep only physical features
    feature_cols = [c for c in headers if c not in ["DOY_frac", "TOD_frac"]]
    col_idx      = [headers.index(c) for c in feature_cols]
    values_feat  = values[:, col_idx]
    df_features  = pd.DataFrame(values_feat, columns=feature_cols)

    # Resolve column display labels
    if column_names is None:
        # Use default publication LaTeX labels if 7 features match the HF dataset, else fall back to raw names
        default_hf_labels = [
            r"$\mathrm{CO}_2$ ($\mathrm{mmol/m}^3$)",
            r"$\mathrm{H}_2\mathrm{O}$ ($\mathrm{mmol/m}^3$)",
            r"$\mathrm{Temperature}$ ($^\circ\mathrm{C}$)",
            r"$\mathrm{Pressure}$ ($\mathrm{kPa}$)",
            r"$U$ ($\mathrm{m/s}$)",
            r"$V$ ($\mathrm{m/s}$)",
            r"$W$ ($\mathrm{m/s}$)",
        ]
        column_names = default_hf_labels if len(feature_cols) == 7 else None

    print(f"Features : {feature_cols}")
    print(f"Samples  : {len(df_features):,}")

    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Figure 1: Pairwise Scatter & Histogram Matrix ─────────────────────────
    print(f"\nGenerating {len(feature_cols)}x{len(feature_cols)} Pairwise Scatter Matrix ({scatter_bins} bins)...")
    plot_pairwise_scatter_matrix(
        data=df_features,
        column_names=column_names,
        bins=scatter_bins,
        save_path=str(out_dir / "pairwise_scatter_matrix.pdf"),
    )

    # ── Figure 2: Lagged Mutual Information Grid ──────────────────────────────
    mi_matrix = compute_lagged_mutual_information(
        data=df_features,
        max_lag=mi_max_lag,
        bins=mi_bins
    )
    
    fig = plot_lagged_mutual_information(
        mi_matrix=mi_matrix,
        column_names=column_names,
        x_tick_scaling=mi_x_tick_scaling,
        save_path=str(out_dir / "lagged_mutual_information_matrix.pdf")
    )
    
    mi_save_path = out_dir / "lagged_mutual_information_matrix.npy"
    np.save(mi_save_path, mi_matrix)
    print(f"Saved computed mutual information matrix to: {mi_save_path}")

    print(f"\nExploratory figures saved under: {out_dir.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Master Manuscript Experiment Runner")
    parser.add_argument(
        "--experiment", 
        type=str, 
        default="gaussian",
        choices=[
            "gaussian", "nonlinear", "lorenz", "high_freq_30min",
            "comparison", "error_analysis", "uncertainty_analysis",
            "pretrained_eval", "exploratory", "all"
        ],
        help="Select the experiment to run"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=200,
        help="Max training epochs per model (default 200; use e.g. 5 for a quick smoke-test)"
    )
    parser.add_argument(
        "--save-predictions",
        action="store_true",
        default=True,
        help="Save raw prediction and truth tensors to disk for zero-inference notebook plotting"
    )
    parser.add_argument(
        "--no-save-predictions",
        action="store_false",
        dest="save_predictions",
        help="Disable saving raw prediction and truth tensors to disk"
    )
    parser.add_argument(
        "--models",
        type=str,
        nargs="+",
        default=["Transformer", "NS_Transformer", "DoT", "NS_DoT", "Flat_NS_DoT"],
        help="Specify which models to run in comparison (default: Transformer, NS-Transformer, DoT, NS-DoT, Flat NS-DoT)"
    )
    args = parser.parse_args()

    if args.experiment == "gaussian" or args.experiment == "all":
        run_gaussian_noise_experiment(save_predictions=args.save_predictions, epochs=args.epochs)
    if args.experiment == "nonlinear" or args.experiment == "all":
        run_nonlinear_sine_experiment(save_predictions=args.save_predictions, epochs=args.epochs)
    if args.experiment == "lorenz" or args.experiment == "all":
        run_lorenz_attractor_experiment(save_predictions=args.save_predictions, epochs=args.epochs)
    if args.experiment == "high_freq_30min" or args.experiment == "all":
        run_high_freq_30min_experiment(save_predictions=args.save_predictions, epochs=args.epochs)
    if args.experiment == "comparison" or args.experiment == "all":
        run_comparison_experiment(save_predictions=args.save_predictions, epochs=args.epochs, models_to_run=args.models)
    if args.experiment == "error_analysis" or args.experiment == "all":
        run_error_analysis_experiment(save_predictions=args.save_predictions, epochs=args.epochs)
    if args.experiment == "uncertainty_analysis" or args.experiment == "all":
        run_uncertainty_analysis_experiment(save_predictions=args.save_predictions, epochs=args.epochs)
    if args.experiment == "pretrained_eval" or args.experiment == "all":
        run_pretrained_evaluation_experiment(save_predictions=args.save_predictions)
    if args.experiment == "exploratory" or args.experiment == "all":
        run_exploratory_analysis()
