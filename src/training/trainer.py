"""
Model Training and Optimization Module.
Implements the core Trainer class managing backpropagation, validation monitoring, 
Early Stopping, TensorBoard logging, and structured run artifact storage.
"""

import csv
import datetime
import os
from pathlib import Path
import torch
import torch.nn as nn
import yaml
from tqdm.auto import tqdm
from torch.utils.tensorboard import SummaryWriter
from src.data.dataset import normalize_data

class EarlyStopping:
    """
    Noise-tolerant early stopping tracker.
    Uses validation loss smoothing and consecutive patience counters to prevent
    premature termination on spikey training/validation loss.
    """
    def __init__(self, patience=10, min_delta=1e-4, smoothing_window=3):
        self.patience = patience
        self.min_delta = min_delta
        self.smoothing_window = smoothing_window
        
        self.val_loss_history = []
        self.best_loss = float('inf')
        self.patience_counter = 0
        self.early_stop = False

    def __call__(self, current_val_loss):
        self.val_loss_history.append(current_val_loss)
        
        # 1. Apply simple moving average smoothing over the last K epochs
        window = min(len(self.val_loss_history), self.smoothing_window)
        smoothed_loss = sum(self.val_loss_history[-window:]) / window
        
        # 2. Check for significant improvement
        if smoothed_loss < (self.best_loss - self.min_delta):
            self.best_loss = smoothed_loss
            self.patience_counter = 0  # Reset patience counter
        else:
            self.patience_counter += 1
            
        # 3. Check patience threshold
        if self.patience_counter >= self.patience:
            self.early_stop = True
            
        return self.early_stop


class Trainer:
    """
    Standardized, high-performance training runner for multivariate time series.
    """
    def __init__(self, config, device: str = "auto"):
        """
        Args:
            config: An AppConfig dataclass snapshot containing model and data configurations.
            device: Overriding device index ('cuda', 'mps', 'cpu', or 'auto', or list 'cuda:0,1').
        """
        self.config = config
        self.device_ids = None
        # 1. Optimal hardware target auto-detection & selection
        if device == "auto" or device is None:
            if torch.cuda.is_available():
                self.device = torch.device("cuda:0")
                self.device_ids = [0]
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")
        elif isinstance(device, str) and "," in device:
            # Handle multi-GPU strings, e.g. "cuda:0,1" or "0,1"
            device_str = device.replace("cuda:", "")
            self.device_ids = [int(x) for x in device_str.split(",")]
            self.device = torch.device(f"cuda:{self.device_ids[0]}")
        else:
            self.device = torch.device(device)
            if self.device.type == "cuda":
                # Default to the specific device index
                idx = self.device.index if self.device.index is not None else 0
                self.device_ids = [idx]
            
        # Programmatically set PyTorch MPS Fallback to CPU for unsupported operators (e.g. aten::remainder)
        if self.device.type == "mps":
            import os
            os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
            print("[INFO] MPS device detected. Automatically enabled PYTORCH_ENABLE_MPS_FALLBACK=1 to handle unsupported operators.")

        print(f"Trainer initialized using device: {self.device} (device_ids: {self.device_ids})")

    def fit(self, model: nn.Module, train_loader, val_loader=None, experiment_name: str = "run", loss_func=None, custom_run_dir=None):
        """
        Executes backpropagation epochs, monitors validation boundaries, 
        and stores structured results.
        """
        # 2. Setup experiment run directory (direct vs fallback)
        if custom_run_dir is not None:
            run_dir = Path(custom_run_dir)
        else:
            run_dir = Path("experiments") / experiment_name
            
        run_dir.mkdir(parents=True, exist_ok=True)
        plot_dir = run_dir / "plots"
        plot_dir.mkdir(exist_ok=True)

        # Save config snapshot for reproducibility
        config_path = run_dir / "config.yaml"
        with open(config_path, "w") as f:
            yaml.dump({
                "data": self.config.data.__dict__,
                "model": self.config.model.__dict__
            }, f)

        # 3. Initialize TensorBoard loggers & Optimizer
        writer = SummaryWriter(log_dir=str(run_dir / "logs"))
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=self.config.data.learning_rate,
            betas=(0.9, 0.999),
            weight_decay=self.config.data.weight_decay
        )
        
        # Determine Loss objective dynamically based on configs/model_config.yaml
        from .losses import DeterministicMSELoss, ProbabilisticGaussianNLLLoss, RobustLossWrapper
        if loss_func is None:
            loss_type = getattr(self.config.model, "loss_type", "nll" if self.config.model.non_stationary else "mse").lower()
            if loss_type == "nll":
                print("Trainer configured with Probabilistic Gaussian Negative Log-Likelihood (NLL) Loss.")
                loss_func = RobustLossWrapper(ProbabilisticGaussianNLLLoss())
            else:
                print("Trainer configured with Deterministic Mean Squared Error (MSE) Loss.")
                loss_func = RobustLossWrapper(DeterministicMSELoss())
        else:
            loss_func = RobustLossWrapper(loss_func)

        # Decouple scheduler step size to scale with the total number of epochs
        step_size = max(5, self.config.data.epochs // 5)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=0.7)
        
        # Configure Automatic Mixed Precision (AMP) parameters
        use_amp = getattr(self.config.model, "use_amp", False)
        amp_device = self.device.type if self.device.type in ("cuda", "cpu", "mps") else "cpu"
        amp_dtype = torch.float32    # default: full precision when AMP is disabled

        if use_amp:
            if self.device.type == "cuda":
                amp_device = "cuda"
                amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            elif self.device.type == "cpu":
                amp_device = "cpu"
                amp_dtype = torch.bfloat16
            elif self.device.type == "mps":
                try:
                    # Check if device_type="mps" is supported in current PyTorch version
                    with torch.autocast(device_type="mps", dtype=torch.float16, enabled=False):
                        amp_device = "mps"
                        amp_dtype = torch.float16
                except Exception:
                    amp_device = "cpu"    # mps autocast unsupported in this PyTorch build; fall back to cpu
                    amp_dtype = torch.bfloat16  # CPU autocast only supports bfloat16
            print(f"Automatic Mixed Precision (AMP) enabled: running on device_type={amp_device} with dtype={amp_dtype}")
        else:
            print(f"Automatic Mixed Precision (AMP) disabled: running in full float32 precision on {amp_device}")
            
        # Send model to the master device first
        model = model.to(self.device)
        
        # Enable DataParallel if multiple GPU devices are targeted
        if self.device.type == "cuda" and self.device_ids is not None and len(self.device_ids) > 1:
            print(f"Registering Multi-GPU DataParallel orchestration on devices: {self.device_ids}")
            model = nn.DataParallel(model, device_ids=self.device_ids)

        best_val_loss = float("inf")
        epoch_history = []
        early_stopping = EarlyStopping(
            patience=getattr(self.config.data, "early_stopping_patience", 10),
            min_delta=getattr(self.config.data, "early_stopping_min_delta", 1e-4),
            smoothing_window=3
        )

        # Save an initial checkpoint BEFORE training starts so best_model.pt always exists
        # even if training diverges (e.g. all NaN losses) and no improvement is ever recorded.
        initial_state = model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict()
        torch.save(initial_state, str(run_dir / "best_model.pt"))

        # 4. Core Epoch Loop
        epochs = self.config.data.epochs
        print(f"Beginning training pipeline for {epochs} epochs...")
        
        # Create a single progress bar tracking training epochs
        epoch_pbar = tqdm(range(1, epochs + 1), desc="Training Progress", leave=True)
        eps = 1e-8
        
        for epoch in epoch_pbar:
            # Training phase
            model.train()
            train_loss = 0.0
            num_train_batches = len(train_loader)
            
            
            for batch in train_loader:
                # Detect shape of batch to support both TimeSeriesDataset (4 values) and Seq2SeqTimeSeriesDataset (6 values)
                if len(batch) == 6:
                    src, tgt_input, tgt_target, src_enc_frac, tgt_input_enc_frac, tgt_target_enc_frac = [b.to(self.device) for b in batch]
                    
                    optimizer.zero_grad()
                    
                    with torch.autocast(device_type=amp_device, dtype=amp_dtype, enabled=use_amp):
                        if self.config.model.is_decoder_only:
                            raise ValueError("Seq2SeqTimeSeriesDataset cannot be used with a Decoder-Only model.")
                        
                        # Forward pass with teacher forcing
                        pred = model(src, tgt_input, src_enc_frac, tgt_input_enc_frac)

                        # Normalize predictions and targets using source statistics for non-stationary models   
                        if self.config.model.non_stationary:
                            # Compute stats from source (temporal axis=1)
                            _, stats = normalize_data(src, method=self.config.data.normalization, axis=1)
                            
                            # Determine the scaling factor dynamically
                            if self.config.data.normalization == "max-min":
                                scale = stats[1] - stats[0]
                            elif self.config.data.normalization == "max-abs":
                                scale = stats[0]
                            else:  # Z-score "mean"
                                scale = stats[1]
                                
                            # Normalize prediction
                            if isinstance(pred, (list, tuple)):
                                pred_mean = pred[0]
                                pred_var = pred[1]
                                pred_mean_norm, _ = normalize_data(pred_mean, method=self.config.data.normalization, stats=stats, axis=1)
                                pred_var_norm = pred_var / (scale**2 + eps) # scale the variance
                                pred = (pred_mean_norm,pred_var_norm)
                            else:
                                pred, _ = normalize_data(pred, method=self.config.data.normalization, stats=stats, axis=1)
                            # Normalize target
                            tgt_target, _ = normalize_data(tgt_target, method=self.config.data.normalization, stats=stats, axis=1)

                        loss = loss_func(pred, tgt_target) / tgt_target.shape[-1]
                else:
                    if not self.config.model.is_decoder_only:
                        raise ValueError(
                            "Standard TimeSeriesDataset (batch size 4) is incompatible with Seq2Seq models "
                            "due to target time-shift differences. Please use Seq2SeqTimeSeriesDataset for Encoder-Decoder architectures."
                        )
                    src, tgt, src_enc_frac, tgt_enc_frac = [b.to(self.device) for b in batch]
                    
                    optimizer.zero_grad()
                    
                    # Forward Pass under Automatic Mixed Precision context
                    with torch.autocast(device_type=amp_device, dtype=amp_dtype, enabled=use_amp):
                        pred = model(src, src_enc_frac)
                        # Normalize predictions and targets using source statistics for non-stationary models
                        if self.config.model.non_stationary:
                            # Compute stats from source (temporal axis=1)
                            _, stats = normalize_data(src, method=self.config.data.normalization, axis=1)

                            # Determine the scaling factor dynamically
                            if self.config.data.normalization == "max-min":
                                scale = stats[1] - stats[0]
                            elif self.config.data.normalization == "max-abs":
                                scale = stats[0]
                            else:  # Z-score "mean"
                                scale = stats[1]

                            # Normalize prediction
                            if isinstance(pred, (list, tuple)):
                                pred_mean = pred[0]
                                pred_var = pred[1]
                                pred_mean_norm, _ = normalize_data(pred_mean, method=self.config.data.normalization, stats=stats, axis=1)
                                pred_var_norm = pred_var / (scale**2 + eps) # scale the variance
                                pred = (pred_mean_norm,pred_var_norm)
                            else:
                                pred, _ = normalize_data(pred, method=self.config.data.normalization, stats=stats, axis=1)
                            # Normalize target
                            tgt, _ = normalize_data(tgt, method=self.config.data.normalization, stats=stats, axis=1)
                        loss = loss_func(pred, tgt) / tgt.shape[-1]

                # NaN guard: skip update if loss exploded to protect gradient state
                loss_val = loss.item()
                if not torch.isfinite(loss):
                    tqdm.write(f"\n[WARNING] NaN/Inf loss detected in batch — skipping gradient update.")
                    optimizer.zero_grad()
                else:
                    loss.backward()
                    # Gradient clipping to prevent exploding limits
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()

                train_loss += loss_val if torch.isfinite(loss) else 0.0

            avg_train_loss = train_loss / num_train_batches
            writer.add_scalar("Loss/Train", avg_train_loss, epoch)

            # Validation phase (if loader is provided)
            avg_val_loss = None
            if val_loader is not None:
                model.eval()
                val_loss = 0.0
                num_val_batches = len(val_loader)
                
                with torch.no_grad():
                    for batch in val_loader:
                        if len(batch) == 6:
                            src, tgt_input, tgt_target, src_enc_frac, tgt_input_enc_frac, tgt_target_enc_frac = [b.to(self.device) for b in batch]
                            
                            # True Autoregressive Validation Loop
                            base_model = model.module if isinstance(model, nn.DataParallel) else model
                            
                            with torch.autocast(device_type=amp_device, dtype=amp_dtype, enabled=use_amp):
                                if self.config.model.non_stationary:
                                    pred = base_model.predict(
                                        src, 
                                        src_enc_frac=src_enc_frac, 
                                        prediction_horizon=self.config.data.prediction_horizon
                                    )
                                else:
                                    pred = base_model.predict(
                                        src, 
                                        prediction_horizon=self.config.data.prediction_horizon
                                    )
                                
                                # Align target shape for comparison
                                loss = nn.MSELoss()(pred, tgt_target) / tgt_target.shape[-1]
                        else:
                            if not self.config.model.is_decoder_only:
                                raise ValueError(
                                    "Standard TimeSeriesDataset (batch size 4) is incompatible with Seq2Seq models "
                                    "due to target time-shift differences. Please use Seq2SeqTimeSeriesDataset for Encoder-Decoder architectures."
                                )
                            src, tgt, src_enc_frac, tgt_enc_frac = [b.to(self.device) for b in batch]
                            
                            with torch.autocast(device_type=amp_device, dtype=amp_dtype, enabled=use_amp):
                                pred = model(src, src_enc_frac)
                                loss = loss_func(pred, tgt) / tgt.shape[-1]
                            
                        val_loss += loss.item()
                        
                avg_val_loss = val_loss / num_val_batches
                writer.add_scalar("Loss/Val", avg_val_loss, epoch)

            # 5. Checkpoint Saving and Early Stopping Check
            scheduler.step()
            current_lr = scheduler.get_last_lr()[0]
            writer.add_scalar("LearningRate", current_lr, epoch)

            # Update global progress bar description/postfix
            pbar_postfix = {
                "loss": f"{avg_train_loss:.4f}",
                "lr": f"{current_lr:.6f}"
            }
            if avg_val_loss is not None:
                pbar_postfix["val_loss"] = f"{avg_val_loss:.4f}"
            epoch_pbar.set_postfix(pbar_postfix)

            # Keep track of history for metrics.csv
            epoch_metrics = {
                "epoch": epoch,
                "train_loss": avg_train_loss,
                "val_loss": avg_val_loss if avg_val_loss is not None else 0.0,
                "learning_rate": current_lr
            }
            epoch_history.append(epoch_metrics)

            # Save the best model (de-wrapping DataParallel module if active)
            target_metric = avg_val_loss if avg_val_loss is not None else avg_train_loss
            if target_metric < best_val_loss:
                best_val_loss = target_metric
                state_dict = model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict()
                torch.save(state_dict, str(run_dir / "best_model.pt"))
                tqdm.write(f"Epoch {epoch:02d} ==> Saved new best model checkpoint (Val/Train Loss: {best_val_loss:.4f})")

            # Early stopping check based on smoothed validation loss
            if avg_val_loss is not None:
                if early_stopping(avg_val_loss):
                    tqdm.write(f"Early stopping triggered at epoch {epoch:02d} (Smoothed validation loss failed to improve for {early_stopping.patience} epochs).")
                    break

        # 6. Save final model weight snapshot and metric summaries
        state_dict = model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict()
        torch.save(state_dict, str(run_dir / "final_model.pt"))
        writer.close()

        # Save metrics to tabular CSV file
        metrics_csv_path = run_dir / "metrics.csv"
        with open(metrics_csv_path, "w", newline="") as f:
            fieldnames = ["epoch", "train_loss", "val_loss", "learning_rate"]
            csv_writer = csv.DictWriter(f, fieldnames=fieldnames)
            csv_writer.writeheader()
            csv_writer.writerows(epoch_history)

        print(f"Training completed successfully! Saved all outputs under: {run_dir.resolve()}")
        return model, run_dir
