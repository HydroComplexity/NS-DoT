"""
PyTorch Dataset Loader Module.
Implements the unified, generic TimeSeriesDataset supporting:
- Flat vs. Non-Flat sequence generation.
- Dynamic global Z-score normalization using pre-computed training statistics.
- DOY/TOD fraction extraction.
"""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

def normalize_data(x, method="mean", stats=None, axis=None, eps=1e-8):
    """
    Centralized data normalization function. Works with both PyTorch Tensors and NumPy arrays.
    
    Args:
        x: Input data (tensor or ndarray).
        method: "mean" (Z-score), "max-min" (MinMax), "max-abs" (MaxAbsolute).
        stats: Pre-computed statistics as a stacked/tuple representation.
               For torch: stacked tensor of shape [2, ...] or tuple/list (stat1, stat2).
               For numpy: stacked array of shape [2, ...] or tuple/list (stat1, stat2).
               If None, computed dynamically along `axis`.
        axis: Axis to compute statistics over if stats is None (e.g., 1 for temporal reduction).
        eps: Small epsilon to avoid division by zero.
        
    Returns:
        normalized_x: Normalized data matching the type of x.
        stats: Stacked statistics matching the type of x.
    """
    is_torch = isinstance(x, torch.Tensor)
    
    if is_torch:
        if stats is None:
            if axis is None:
                raise ValueError("axis must be specified if stats is None")
            if method == "max-min":
                stat1 = torch.amin(x, dim=axis, keepdim=True)
                stat2 = torch.amax(x, dim=axis, keepdim=True)
            elif method == "max-abs":
                stat1 = torch.amax(torch.abs(x), dim=axis, keepdim=True)
                stat2 = torch.zeros_like(stat1)
            else: # "mean"
                stat1 = torch.mean(x, dim=axis, keepdim=True)
                stat2 = torch.std(x, dim=axis, keepdim=True)
            stats = torch.stack((stat1, stat2))
        else:
            if isinstance(stats, (list, tuple)):
                stat1, stat2 = stats
            else:
                stat1, stat2 = stats[0], stats[1]
                
        if method == "max-min":
            normalized_x = (x - stat1) / (stat2 - stat1 + eps)
        elif method == "max-abs":
            normalized_x = x / (stat1 + eps)
        else: # "mean"
            normalized_x = (x - stat1) / (stat2 + eps)
            
    else: # NumPy ndarray
        if stats is None:
            if axis is None:
                raise ValueError("axis must be specified if stats is None")
            if method == "max-min":
                stat1 = np.min(x, axis=axis, keepdims=True)
                stat2 = np.max(x, axis=axis, keepdims=True)
            elif method == "max-abs":
                stat1 = np.max(np.abs(x), axis=axis, keepdims=True)
                stat2 = np.zeros_like(stat1)
            else: # "mean"
                stat1 = np.mean(x, axis=axis, keepdims=True)
                stat2 = np.std(x, axis=axis, keepdims=True)
            stats = np.stack((stat1, stat2))
        else:
            if isinstance(stats, (list, tuple)):
                stat1, stat2 = stats
            else:
                stat1, stat2 = stats[0], stats[1]
            
            if isinstance(stat1, torch.Tensor):
                stat1 = stat1.cpu().numpy()
            if isinstance(stat2, torch.Tensor):
                stat2 = stat2.cpu().numpy()
                
        if method == "max-min":
            normalized_x = (x - stat1) / (stat2 - stat1 + eps)
        elif method == "max-abs":
            normalized_x = x / (stat1 + eps)
        else: # "mean"
            normalized_x = (x - stat1) / (stat2 + eps)
            
    return normalized_x, stats


def denormalize_data(x, method="mean", stats=None, eps=1e-8):
    """
    Centralized data denormalization function. Works with both PyTorch Tensors and NumPy arrays.
    
    Args:
        x: Normalized input data (tensor or ndarray).
        method: "mean", "max-min", "max-abs".
        stats: Stacked/tuple statistics.
        eps: Small epsilon to avoid division by zero.
        
    Returns:
        denormalized_x matching the type of x.
    """
    is_torch = isinstance(x, torch.Tensor)
    
    if isinstance(stats, (list, tuple)):
        stat1, stat2 = stats
    else:
        stat1, stat2 = stats[0], stats[1]
        
    if is_torch:
        if not isinstance(stat1, torch.Tensor):
            stat1 = torch.tensor(stat1, dtype=x.dtype, device=x.device)
        if not isinstance(stat2, torch.Tensor) and not isinstance(stat2, (int, float)):
            stat2 = torch.tensor(stat2, dtype=x.dtype, device=x.device)
            
        if method == "max-min":
            return (x * (stat2 - stat1 + eps)) + stat1
        elif method == "max-abs":
            return x * (stat1 + eps)
        else: # "mean"
            return (x * stat2) + stat1
    else:
        if isinstance(stat1, torch.Tensor):
            stat1 = stat1.cpu().numpy()
        if isinstance(stat2, torch.Tensor):
            stat2 = stat2.cpu().numpy()
            
        if method == "max-min":
            return (x * (stat2 - stat1 + eps)) + stat1
        elif method == "max-abs":
            return x * (stat1 + eps)
        else: # "mean"
            return (x * stat2) + stat1


class TimeSeriesDataset(Dataset):
    """
    Modular PyTorch Dataset class for multivariate time series data.
    """
    def __init__(
        self,
        data: pd.DataFrame,
        history_length: int = 10,
        prediction_horizon: int = 10,
        feature_length: int = 7,
        stride: int = 1,
        mean: torch.Tensor = None,
        std: torch.Tensor = None,
        min_val: torch.Tensor = None,
        max_val: torch.Tensor = None,
        max_abs: torch.Tensor = None,
        normalization_method: str = "mean",
        use_temporal_encodings: bool = None
    ):
        """
        Args:
            data: Raw input pandas DataFrame containing the features.
            history_length: Context window sequence length (N).
            prediction_horizon: Forecast horizon length (PH).
            feature_length: Number of time series variables.
            stride: Jumps
            mean: Pre-calculated global training set mean tensor (for stationary Z-scaling).
            std: Pre-calculated global training set std tensor (for stationary Z-scaling).
            min_val: Pre-calculated global training set minimum tensor (for MinMax scaling).
            max_val: Pre-calculated global training set maximum tensor (for MinMax scaling).
            max_abs: Pre-calculated global training set max absolute tensor (for MaxAbsolute scaling).
            normalization_method: "mean" for Z-score; "max-min" for MinMax scaling; "max-abs" for MaxAbsolute scaling.
            use_temporal_encodings: Explicitly configure DOY/TOD temporal coordinates.
                                    If None, auto-detected from column headers.
        """
        self.history_length = history_length
        self.prediction_horizon = prediction_horizon
        self.feature_length = feature_length
        self.stride = stride

        # 1. Auto-detect and extract DOY and TOD calendar columns
        headers = list(data.columns)
        self.use_temporal_encodings = use_temporal_encodings
        
        if self.use_temporal_encodings is None:
            # Auto-detect calendar variables
            if "DOY_frac" in headers and "TOD_frac" in headers:
                self.use_temporal_encodings = True
            else:
                self.use_temporal_encodings = False

        if self.use_temporal_encodings:
            # First two columns are temporal fractions; remaining columns are features
            self.enc_frac = data.iloc[:, :2].values.astype(np.float32)
            self.raw_features = data.iloc[:, 2:].values.astype(np.float32)
        else:
            self.enc_frac = None
            self.raw_features = data.values.astype(np.float32)

        # Ensure correct feature count alignment
        if self.raw_features.shape[1] != self.feature_length:
            raise ValueError(
                f"Feature dimension mismatch: expected {self.feature_length} channels, "
                f"found {self.raw_features.shape[1]} in data."
            )

        # 2. Apply global stationary normalization if statistics are provided
        self.mean = mean
        self.std = std
        self.min_val = min_val
        self.max_val = max_val
        self.max_abs = max_abs
        self.normalization_method = normalization_method

        has_stats = False
        stats = None
        if self.normalization_method == "max-min" and self.min_val is not None and self.max_val is not None:
            stats = (self.min_val, self.max_val)
            has_stats = True
        elif self.normalization_method == "max-abs" and self.max_abs is not None:
            stats = (self.max_abs, 0.0)
            has_stats = True
        elif self.normalization_method == "mean" and self.mean is not None and self.std is not None:
            stats = (self.mean, self.std)
            has_stats = True

        if has_stats:
            features_norm, _ = normalize_data(self.raw_features, method=self.normalization_method, stats=stats)
            self.features = features_norm.astype(np.float32)
        else:
            self.features = self.raw_features

    def __len__(self):
        # Calculate sequence count based on sliding window size and stride
        total_len = len(self.features) - self.history_length - self.prediction_horizon + 1
        if total_len <= 0:
            return 0
        return total_len // self.stride

    def __getitem__(self, i):
        start = i * self.stride
        
        # Historical context window
        src_slice = self.features[start : start + self.history_length]
        # Future prediction target window (shifted by prediction horizon)
        tgt_slice = self.features[start + self.prediction_horizon : start + self.history_length + self.prediction_horizon]
        
        if self.use_temporal_encodings:
            src_enc_frac = self.enc_frac[start : start + self.history_length]
            tgt_enc_frac = self.enc_frac[start + self.prediction_horizon : start + self.history_length + self.prediction_horizon]
        else:
            src_enc_frac = np.zeros((self.history_length, 2), dtype=np.float32)
            tgt_enc_frac = np.zeros((self.history_length, 2), dtype=np.float32)

        # Keep multidimensional sequence shape [SeqLen, feature_length]
        src = torch.tensor(src_slice, dtype=torch.float32)
        tgt = torch.tensor(tgt_slice, dtype=torch.float32)

        src_enc_frac = torch.tensor(src_enc_frac, dtype=torch.float32)
        tgt_enc_frac = torch.tensor(tgt_enc_frac, dtype=torch.float32)

        # Return structured inputs (masks will be generated in the code itself (same simple causal mask for all samples))
        return src, tgt, src_enc_frac, tgt_enc_frac


class Seq2SeqTimeSeriesDataset(TimeSeriesDataset):
    """
    Dataset loader specialized for Encoder-Decoder models.
    Slices history [t-N : t] for the encoder, and future targets [t : t+PH] for the decoder.
    For training decoder that makes predictions over the entire PH horizon recursively.
    """
    def __getitem__(self, i):
        start = i * self.stride
        
        # 1. Historical context window [t-N : t]
        src_slice = self.features[start : start + self.history_length]
        
        # 2. Decoder Input sequence [t : t+PH-1] (shifted right by 1 step, starts at last observed step)
        tgt_input_slice = self.features[start + self.history_length - 1 : start + self.history_length + self.prediction_horizon - 1]
        
        # 3. Ground Truth Loss Target [t+1 : t+PH]
        tgt_target_slice = self.features[start + self.history_length : start + self.history_length + self.prediction_horizon]
        
        if self.use_temporal_encodings:
            src_enc_frac = self.enc_frac[start : start + self.history_length]
            tgt_input_enc_frac = self.enc_frac[start + self.history_length - 1 : start + self.history_length + self.prediction_horizon - 1]
            tgt_target_enc_frac = self.enc_frac[start + self.history_length : start + self.history_length + self.prediction_horizon]
        else:
            src_enc_frac = np.zeros((self.history_length, 2), dtype=np.float32)
            tgt_input_enc_frac = np.zeros((self.prediction_horizon, 2), dtype=np.float32)
            tgt_target_enc_frac = np.zeros((self.prediction_horizon, 2), dtype=np.float32)

        # Keep multidimensional sequence shape [SeqLen, feature_length]
        src = torch.tensor(src_slice, dtype=torch.float32)
        tgt_input = torch.tensor(tgt_input_slice, dtype=torch.float32)
        tgt_target = torch.tensor(tgt_target_slice, dtype=torch.float32)

        src_enc_frac = torch.tensor(src_enc_frac, dtype=torch.float32)
        tgt_input_enc_frac = torch.tensor(tgt_input_enc_frac, dtype=torch.float32)
        tgt_target_enc_frac = torch.tensor(tgt_target_enc_frac, dtype=torch.float32)

        return src, tgt_input, tgt_target, src_enc_frac, tgt_input_enc_frac, tgt_target_enc_frac
