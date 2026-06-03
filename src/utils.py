"""
Geoscientific Evaluation Metrics Module.
Implements the core statistical metrics: Nash-Sutcliffe Efficiency (NSE),
Kullback-Leibler Divergence (D_KL), RMSE, MAE, and percent bias.
"""

import numpy as np
import torch
import torch.nn.functional as F

def calculate_evaluation_metrics(pred: torch.Tensor, obs: torch.Tensor, bins: int = 50) -> dict:
    """
    Computes geoscientific and statistical metrics between predicted and observed sequences.
    Compatible with both PyTorch tensors and NumPy arrays (converts to CPU tensors on the fly).
    
    Args:
        pred: Predicted tensor of shape [Samples, Features]
        obs: Observed ground-truth tensor of shape [Samples, Features]
        bins: Histogram bins used to evaluate probability density functions for D_KL.
        
    Returns:
        losses: Dictionary containing:
            - 'rmse': Root Mean Squared Error (per feature)
            - 'mae': Mean Absolute Error (per feature)
            - 'nse': Nash-Sutcliffe Efficiency (per feature)
            - 'pbias': Percent Bias (per feature)
            - 'D_KL': Kullback-Leibler Divergence (per feature)
    """
    # 1. Standardize types to PyTorch CPU tensors
    if isinstance(pred, np.ndarray):
        pred_tensor = torch.from_numpy(pred).float()
    else:
        pred_tensor = pred.detach().cpu().float()

    if isinstance(obs, np.ndarray):
        obs_tensor = torch.from_numpy(obs).float()
    else:
        obs_tensor = obs.detach().cpu().float()

    # Shape matching check
    if pred_tensor.shape != obs_tensor.shape:
        raise ValueError(
            f"Shape mismatch: predictions {pred_tensor.shape} != observations {obs_tensor.shape}."
        )

    samples = obs_tensor.size(0)
    features = obs_tensor.size(1)

    # 2. Filter out NaN values safely
    valid_mask = ~torch.isnan(pred_tensor).any(dim=1)
    obs_clean = obs_tensor[valid_mask]
    pred_clean = pred_tensor[valid_mask]
    samples_clean = obs_clean.size(0)

    # Early exit: if every prediction row is NaN (e.g. completely diverged model),
    # return NaN-filled metric arrays rather than crashing with empty-tensor errors.
    nan_fill = np.full(features, float("nan"))
    if samples_clean == 0:
        return {
            "rmse":  nan_fill.copy(),
            "mae":   nan_fill.copy(),
            "nse":   nan_fill.copy(),
            "pbias": nan_fill.copy(),
            "D_KL":  nan_fill.copy(),
        }

    metrics = {}

    # 3. Core Geoscientific Metrics
    # RMSE and MAE
    metrics['rmse'] = torch.sqrt(torch.sum((obs_clean - pred_clean) ** 2, dim=0) / samples_clean).numpy()
    metrics['mae'] = (torch.sum(torch.abs(obs_clean - pred_clean), dim=0) / samples_clean).numpy()
    
    # Nash-Sutcliffe Efficiency (NSE)
    obs_mean = torch.mean(obs_clean, dim=0)
    numerator = torch.sum((obs_clean - pred_clean) ** 2, dim=0)
    denominator = torch.sum((obs_clean - obs_mean) ** 2, dim=0)
    
    # Handle division by zero division safely
    denominator = torch.where(denominator == 0.0, torch.ones_like(denominator) * 1e-8, denominator)
    metrics['nse'] = (1.0 - (numerator / denominator)).numpy()

    # Percent Bias (PBIAS)
    sum_obs = torch.sum(obs_clean, dim=0)
    sum_obs = torch.where(sum_obs == 0.0, torch.ones_like(sum_obs) * 1e-8, sum_obs)
    metrics['pbias'] = (torch.sum(obs_clean - pred_clean, dim=0) / sum_obs * 100.0).numpy()

    # 4. Probability Density Function and Kullback-Leibler Divergence (D_KL)
    kl_divs = []
    epsilon = 1e-10
    
    for f in range(features):
        obs_feat = obs_clean[:, f]
        pred_feat = pred_clean[:, f]
        
        # Define historical bounds
        min_val = float(min(obs_feat.min(), pred_feat.min()))
        max_val = float(max(obs_feat.max(), pred_feat.max()))
        if min_val == max_val:
            max_val += 1.0
            
        # Extract histogram bins
        p_hist = torch.histogram(obs_feat, bins=bins, range=(min_val, max_val)).hist
        q_hist = torch.histogram(pred_feat, bins=bins, range=(min_val, max_val)).hist
        
        # Convert to probability mass distributions
        p_prob = (p_hist / p_hist.sum()) + epsilon
        q_prob = (q_hist / q_hist.sum()) + epsilon
        
        # Compute Shannon KL Divergence: KL(P || Q)
        kl = torch.sum(p_prob * torch.log2(p_prob / q_prob))
        kl_divs.append(float(kl.item()))

    metrics['D_KL'] = np.array(kl_divs)
    
    return metrics
