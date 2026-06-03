import os
import sys
# Programmatically enable PyTorch MPS CPU fallback for unsupported operators (like aten::remainder)
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import glob
import json
import gc
import random
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

# Add root folder to system path to import src modules
sys.path.append(str(Path(__file__).parent.resolve()))

from src.config import load_config
from src.models.backbone import make_model
from src.data.dataset import TimeSeriesDataset
from src.data.pipeline import compute_global_stats
from src.training.losses import RobustLossWrapper, ProbabilisticGaussianNLLLoss, DeterministicMSELoss

import argparse

def run_pretraining(data_dir: str = "data/processed/HF_2023", weights_dir: str = "weights/HF_2023"):
    print("="*60)
    print("MEMORY-EFFICIENT SHUFFLED PRETRAINING ENGINE")
    print("="*60)
    print(f"Data Source Directory : {Path(data_dir).resolve()}")
    print(f"Weights Save Directory: {Path(weights_dir).resolve()}")
    print("="*60)

    # 1. Setup save locations inside stable weights folder
    save_dir = Path(weights_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # 2. Find monthly processed .pt files inside the target dataset directory
    search_dir = Path(data_dir)
    if not search_dir.exists():
        search_dir.mkdir(parents=True, exist_ok=True)
        print(f"Created data directory at: {search_dir.resolve()}")
        print("Please place your training monthly files (e.g. 2023-01_clean.pt) inside that folder.")
        return
        
    pt_files = sorted(glob.glob(str(search_dir / "*.pt")))
    if not pt_files:
        print(f"Error: No processed monthly .pt files found in {search_dir.resolve()}")
        return

    print(f"Detected {len(pt_files)} processed files for pretraining:")
    for f in pt_files:
        print(f"  - {Path(f).name}")

    # 3. Load configurations & determine statistics need
    config = load_config("configs")
    config.model.is_decoder_only = True
    config.model.non_stationary = True
    config.model.flat = True
    config.data.pretrain_epochs = 5
    
    epochs = getattr(config.data, "pretrain_epochs", 10)
    batch_size = config.data.batch_size
    history_length = config.data.history_length
    prediction_horizon = config.data.prediction_horizon
    
    # Read first file briefly to extract feature length and temporal metadata
    sample_data = torch.load(pt_files[0], weights_only=False)
    headers = sample_data['headers']
    use_temporal = True if "DOY_frac" in headers and "TOD_frac" in headers else False
    feature_length = len(headers) - 2 if use_temporal else len(headers)
    del sample_data
    gc.collect()

    # Calculate global annual statistics ONLY if model is Stationary (non_stationary = False)
    global_mean, global_std, global_min, global_max = None, None, None, None
    if not config.model.non_stationary:
        stats_dict = compute_global_stats(pt_files, headers)
        global_mean = stats_dict['mean']
        global_std = stats_dict['std']
        global_min = stats_dict['min']
        global_max = stats_dict['max']

    # 4. Save pretraining configurations for inference load-back
    pretrain_config = {
        "model_type": "Flat_NS-DoT" if config.model.non_stationary else "Flat_Stationary",
        "is_decoder_only": True,
        "non_stationary": config.model.non_stationary,
        "flat": True,
        "history_length": history_length,
        "prediction_horizon": prediction_horizon,
        "feature_length": feature_length,
        "d_model": config.model.d_model,
        "d_ff": config.model.d_ff,
        "h": config.model.h,
        "use_temporal_encodings": use_temporal,
        "loss_type": getattr(config.model, "loss_type", "nll" if config.model.non_stationary else "mse").lower(),
        "pretraining_files": [Path(f).name for f in pt_files]
    }
    
    with open(save_dir / "pretrain_config.json", "w") as f:
        json.dump(pretrain_config, f, indent=4)
    print(f"Pretraining configuration registered to: {save_dir / 'pretrain_config.json'}")

    # 5. Compile Model Backbone
    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu"))
    print(f"Compiling Flat NS-DoT model on {device}...")
    model = make_model(
        is_decoder_only=True,
        non_stationary=config.model.non_stationary,
        flat=True,
        history_length=history_length,
        prediction_horizon=prediction_horizon,
        feature_length=feature_length,
        N=config.model.N,
        d_model=config.model.d_model,
        d_ff=config.model.d_ff,
        h=config.model.h,
        dropout=config.model.dropout,
        use_temporal_encodings=use_temporal
    )
    model.to(device)

    # 6. Check for existing checkpoints to support space-efficient Resume capability
    start_epoch = 1
    start_file_idx = 0
    resume_shuffled_files = None
    resume_epoch_losses = []
    best_loss = float('inf')
    latest_ckpt_path = save_dir / "latest_checkpoint.pt"
    best_ckpt_path = save_dir / "best_checkpoint.pt"
    
    if latest_ckpt_path.exists():
        try:
            checkpoint = torch.load(latest_ckpt_path, map_location=device, weights_only=False)
            start_epoch = checkpoint.get('epoch', 1)
            start_file_idx = checkpoint.get('file_idx', 0)
            resume_shuffled_files = checkpoint.get('shuffled_files', None)
            resume_epoch_losses = checkpoint.get('epoch_losses', [])
            best_loss = checkpoint.get('best_loss', float('inf'))
            model.load_state_dict(checkpoint['state_dict'])
            
            # If checkpoint was saved at the end of the epoch, advance to the next epoch
            if start_file_idx >= len(pt_files):
                start_epoch += 1
                start_file_idx = 0
                resume_shuffled_files = None
                resume_epoch_losses = []
                
            print(f"Found existing state. Resuming pretraining from Epoch {start_epoch}, File {start_file_idx + 1} | Best Loss so far: {best_loss:.6f}")
        except Exception as e:
            print(f"Could not parse latest checkpoint state dict. Starting pretraining from scratch. Error: {e}")
    else:
        print("No existing checkpoints found. Starting pretraining from scratch.")

    # 7. Optimizer and Loss Setup
    optimizer = torch.optim.Adam(model.parameters(), lr=config.data.learning_rate, weight_decay=config.data.weight_decay)
    
    loss_type = getattr(config.model, "loss_type", "nll" if config.model.non_stationary else "mse").lower()
    if loss_type == "nll":
        print("Using Probabilistic Gaussian Negative Log-Likelihood (NLL) Loss.")
        loss_func = RobustLossWrapper(ProbabilisticGaussianNLLLoss())
    else:
        print("Using Deterministic Mean Squared Error (MSE) Loss.")
        loss_func = RobustLossWrapper(DeterministicMSELoss())

    # 8. Out-of-Memory Shuffled Training Loop
    if start_epoch > epochs:
        print(f"Already trained up to Epoch {start_epoch-1} (Max Epochs: {epochs}). Done!")
        return

    print(f"Starting training loop from Epoch {start_epoch} to {epochs}...")
    for epoch in range(start_epoch, epochs + 1):
        model.train()
        
        # Restore shuffled files if resuming in the middle of this epoch, otherwise shuffle new order
        if epoch == start_epoch and resume_shuffled_files is not None:
            shuffled_files = resume_shuffled_files
            print(f"\n--- Resuming Epoch {epoch}/{epochs} (Restored Shuffled File Order: {[Path(f).name for f in shuffled_files]}) ---")
        else:
            shuffled_files = pt_files.copy()
            random.shuffle(shuffled_files)
            print(f"\n--- Epoch {epoch}/{epochs} (Shuffled File Order: {[Path(f).name for f in shuffled_files]}) ---")
        
        # Restore already computed losses for the epoch if resuming, otherwise start fresh
        if epoch == start_epoch and resume_epoch_losses:
            epoch_losses = resume_epoch_losses.copy()
        else:
            epoch_losses = []
            
        # Determine the start file index inside the epoch loop
        curr_start_file_idx = start_file_idx if epoch == start_epoch else 0
        
        for file_idx, pt_file in enumerate(shuffled_files):
            # Skip files already processed in this epoch
            if file_idx < curr_start_file_idx:
                continue
                
            file_name = Path(pt_file).name
            print(f"  [{file_idx + 1}/{len(shuffled_files)}] Loading monthly dataset: {file_name}...")
            
            # Load single month to keep memory footprint under 1 GB
            data = torch.load(pt_file, weights_only=False)
            values = data['values'].cpu().numpy() if isinstance(data['values'], torch.Tensor) else data['values']
            df_month = pd.DataFrame(values, columns=data['headers'])
            
            # Create Dataset (passing global stats if Stationary)
            dataset = TimeSeriesDataset(
                df_month,
                history_length=history_length,
                prediction_horizon=prediction_horizon,
                feature_length=feature_length,
                stride=config.data.stride,
                mean=global_mean,
                std=global_std,
                min_val=global_min,
                max_val=global_max,
                normalization_method=config.data.normalization,
                use_temporal_encodings=use_temporal
            )
            # Calculate a safe, portable num_workers (min of 8 or 1/2 of physical CPU cores)
            num_workers = min(8, (os.cpu_count() or 2) // 2)
            dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
            
            # Inner training steps loop
            file_loss = 0.0
            train_pbar = tqdm(dataloader, desc=f"  Training {file_name}", leave=True)
            
            for batch in train_pbar:
                src, tgt, src_enc_frac, tgt_enc_frac = [b.to(device) for b in batch]
                
                optimizer.zero_grad()
                pred = model(src, src_enc_frac)
                loss = loss_func(pred, tgt)
                
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                
                file_loss += loss.item()
                train_pbar.set_postfix({"loss": f"{loss.item():.4f}"})
            
            avg_file_loss = file_loss / len(dataloader)
            epoch_losses.append(avg_file_loss)
            print(f"  [{file_idx + 1}/{len(shuffled_files)}] Finished {file_name} | Average Loss: {avg_file_loss:.6f}")
            
            # SAVE CHECKPOINT AFTER EACH FILE (Space-efficient, contains metadata to support exact file-level resume)
            latest_state = {
                'epoch': epoch,
                'file_idx': file_idx + 1,  # Indicates we completed file_idx
                'shuffled_files': shuffled_files,
                'epoch_losses': epoch_losses,
                'state_dict': model.state_dict(),
                'best_loss': best_loss
            }
            torch.save(latest_state, latest_ckpt_path)
            print(f"  ==> Saved intermediate state checkpoint (Epoch {epoch}, File {file_idx + 1}) to: {latest_ckpt_path.name}")
            
            # Delete dataset references immediately and force garbage collection
            del dataloader, dataset, df_month, data
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        avg_epoch_loss = sum(epoch_losses) / len(epoch_losses)
        print(f"Epoch {epoch:02d}/{epochs:02d} complete | Global Epoch Loss: {avg_epoch_loss:.6f}")
        
        # Save a single space-efficient latest state checkpoint tracking metadata
        latest_state = {
            'epoch': epoch,
            'state_dict': model.state_dict(),
            'best_loss': best_loss
        }
        torch.save(latest_state, latest_ckpt_path)
        print(f"==> Saved latest state checkpoint to: latest_checkpoint.pt")
        
        # Check and update best weights separately
        if avg_epoch_loss < best_loss:
            best_loss = avg_epoch_loss
            latest_state['best_loss'] = best_loss  # Update active best tracking
            torch.save(latest_state, latest_ckpt_path)
            torch.save(model.state_dict(), best_ckpt_path)
            print(f"==> New best loss achieved! Saved best model weights to: best_checkpoint.pt")

    print("\nPretraining completed successfully!")
    print(f"All checkpoints and pretraining configs saved under: {save_dir.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multipurpose Time Series Pretraining CLI Engine")
    parser.add_argument(
        "--data-dir", 
        type=str, 
        default="data/processed/HF_2023_monthly",
        help="Path to folder containing processed monthly training .pt files"
    )
    parser.add_argument(
        "--weights-dir", 
        type=str, 
        default="weights/HF_2023",
        help="Target folder path inside project root where pretrained weight checkpoints are stored"
    )
    args = parser.parse_args()

    run_pretraining(data_dir=args.data_dir, weights_dir=args.weights_dir)
