"""
OS-Agnostic Plotting and Visualization Module.
Implements modular charting utilities for time series forecasting models,
designed strictly for zero-redundancy metric parsing and high-impact paper publication.
"""

import math
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from pathlib import Path

# Set harmonious, high-contrast style sheets for papers
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')

# Force plot outlines (spines) and ticks to be standard black instead of the style's default grey
plt.rcParams['axes.edgecolor'] = 'black'
plt.rcParams['xtick.color'] = 'black'
plt.rcParams['ytick.color'] = 'black'

# Prevent axes, ticks, and text labels from being rasterized by pulling them above the 2.5 zorder threshold
plt.rcParams['axes.axisbelow'] = False

# Enable tick marks and make them point outward
plt.rcParams['xtick.bottom'] = True
plt.rcParams['ytick.left'] = True
plt.rcParams['xtick.direction'] = 'out'
plt.rcParams['ytick.direction'] = 'out'
plt.rcParams['xtick.major.size'] = 4.0
plt.rcParams['ytick.major.size'] = 4.0
plt.rcParams['xtick.major.width'] = 1.0
plt.rcParams['ytick.major.width'] = 1.0

# Global DPI settings for figure exports
PLOT_DPI_PDF = 300
PLOT_DPI_EPS = 300

def tensor_to_numpy(t) -> np.ndarray:
    """Safely converts any PyTorch tensor to a standard CPU NumPy array."""
    if isinstance(t, torch.Tensor):
        return t.detach().cpu().numpy()
    return np.array(t)


def get_roman_numeral(n: int) -> str:
    """Returns the Roman numeral for a given index."""
    romans = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"]
    if 0 <= n < len(romans):
        return romans[n]
    return str(n + 1)


def plot_training_loss(metrics_csv_path: str, save_path: str = None) -> plt.Figure:
    """
    Plots training and validation loss decay curves from a saved metrics CSV.
    Supports saving both PDF and EPS vector formats.
    """
    df = pd.read_csv(Path(metrics_csv_path))
    
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.grid(True, linestyle=":", color="lightgray")
    
    ax.plot(df['epoch'].values, df['train_loss'].values, label='Train Loss', color='#5D90BF', linewidth=1.5)
    if 'val_loss' in df.columns and df['val_loss'].sum() > 0:
        ax.plot(df['epoch'].values, df['val_loss'].values, label='Val Loss', color='#F19D52', linewidth=1.5, linestyle='--')
        
    ax.set_title("Training Loss Convergence", fontsize=12, fontweight='bold')
    ax.set_xlabel("Epochs", fontsize=10)
    ax.set_ylabel("Loss Magnitude", fontsize=10)
    ax.legend(frameon=True, facecolor='white', edgecolor='lightgray')
    
    plt.tight_layout()
    
    if save_path is not None:
        path = Path(save_path)
        fig.savefig(path, dpi=PLOT_DPI_PDF, bbox_inches='tight')
        
        # Save matching EPS file
        eps_path = path.with_suffix('.eps')
        fig.savefig(eps_path, dpi=PLOT_DPI_EPS, bbox_inches='tight')
        print(f"Loss plots saved to: {path.name} & {eps_path.name}")
        
    return fig


def plot_individual_predictions(
    pred: np.ndarray,
    obs: np.ndarray,
    column_names: list,
    save_path: str = None
) -> plt.Figure:
    """
    Plots simple stacked time series line overlays of predictions vs. observations.
    """
    pred_np = tensor_to_numpy(pred)
    obs_np = tensor_to_numpy(obs)
    
    feature_length = pred_np.shape[-1]
    fig_cols = 2
    fig_rows = int(math.ceil(feature_length / fig_cols))
    
    fig, axes = plt.subplots(fig_rows, fig_cols, figsize=(12, fig_rows * 3.5))
    axes = axes.flatten()
    
    for i in range(feature_length):
        ax = axes[i]
        ax.grid(True, linestyle=":", color="lightgray")
        
        ax.plot(obs_np[:, i], label='Observed', color='#5D90BF', linewidth=0.8)
        ax.plot(pred_np[:, i], label='Predicted', color='#F19D52', linewidth=0.8, linestyle='--')
        
        ax.set_title(column_names[i], fontsize=11, fontweight='bold')
        ax.legend(frameon=True, facecolor='white', edgecolor='lightgray')
        ax.set_xlabel("Time Step (Index)", fontsize=9)
        
    # Clean up empty subplots
    for j in range(feature_length, len(axes)):
        fig.delaxes(axes[j])
        
    plt.tight_layout()
    
    if save_path is not None:
        path = Path(save_path)
        fig.savefig(path, dpi=PLOT_DPI_PDF, bbox_inches='tight')
        fig.savefig(path.with_suffix('.eps'), dpi=PLOT_DPI_EPS, bbox_inches='tight')
        
    return fig


def plot_joint_evaluation_figure(
    pred: np.ndarray,
    obs: np.ndarray,
    column_names: list,
    metrics_dict: dict,
    save_path: str = None,
    bins: int = 50,
    tick_start: int = None,
    ticks_every: float = None,
    pred_std: np.ndarray = None,
    obs_label: str = "Observed",
    x_ticks_vals: tuple = None,
    x_label: str = None,
    legend_idx: int = 2
) -> plt.Figure:
    """
    Dynamic Multi-Panel Publication-Ready Figure.
    Generates a unified 3-column evaluation panel matching exact manuscript specifications:
    - Column A: Time Series line plots of observed vs. predicted, with optional predicted standard deviation bands (+- 1 sigma) shaded at alpha=0.25.
    - Column B: Observed vs. Predicted Correlation Scatter plots (shares A y-axis, label hidden).
    - Column C: Probability Distribution Overlay (PDF) with right-side y-axis ticks.
    """
    pred_np = tensor_to_numpy(pred)
    obs_np = tensor_to_numpy(obs)
    std_np = tensor_to_numpy(pred_std) if pred_std is not None else None

    # Remove NaN values to clean up statistics
    nan_mask = ~np.isnan(pred_np).any(axis=1)
    pred_clean = pred_np[nan_mask]
    obs_clean = obs_np[nan_mask]
    std_clean = std_np[nan_mask] if std_np is not None else None

    feature_length = pred_clean.shape[-1]
    fig, axes = plt.subplots(
        feature_length, 3, 
        figsize=(15, 2.5 * feature_length), 
        gridspec_kw={'width_ratios': [4, 1, 1]}
    )
    if feature_length == 1:
        axes = axes[np.newaxis, :]

    # 1. Standardize column index loops
    for i in range(feature_length):
        ax_line = axes[i, 0]
        ax_scat = axes[i, 1]
        ax_dist = axes[i, 2]

        # Get Roman numerals matching paper variables (e.g. I. X, II. Y, III. Z)
        roman_num = get_roman_numeral(i)

        # ----------------------------------------------------
        # COLUMN A: TIME SERIES LINE OVERLAY WITH OPTIONAL +-1 SIGMA BANDS
        # ----------------------------------------------------
        ax_line.grid(True, linestyle=":", color="lightgray")
        
        if std_clean is not None:
            # Shaded 1-sigma uncertainty band
            low_bound = pred_clean[:, i] - std_clean[:, i]
            high_bound = pred_clean[:, i] + std_clean[:, i]
            ax_line.fill_between(
                range(len(pred_clean)),
                low_bound,
                high_bound,
                color='#F19D52',
                alpha=0.25,
                rasterized=True
            )
            
        ax_line.plot(obs_clean[:, i], label=obs_label, color='#5D90BF', linewidth=0.7, linestyle='--', rasterized=True)
        ax_line.plot(pred_clean[:, i], label='Predictions', color='#F19D52', linewidth=0.7, rasterized=True)
        
        ax_line.set_ylabel(f"{roman_num}. {column_names[i]}", fontsize=14, fontweight='normal')
        if i == 0:
            ax_line.set_title("A", fontsize=14, fontweight='normal')
            
        if x_ticks_vals is not None:
            t_start, t_end = x_ticks_vals
            N = obs_clean.shape[0]
            if ticks_every is not None:
                tick_vals = np.arange(t_start, t_end + ticks_every * 0.5, ticks_every)
            else:
                tick_vals = np.linspace(t_start, t_end, 5)
            tick_indices = (tick_vals - t_start) / (t_end - t_start) * (N - 1)
            tick_labels  = [f"{v:.1f}".rstrip("0").rstrip(".") for v in tick_vals]
            ax_line.set_xticks(tick_indices)
            ax_line.set_xticklabels(tick_labels)
            if i == feature_length - 1:
                ax_line.set_xlabel(x_label if x_label is not None else "Time", fontsize=12)
        elif tick_start is not None:
            if obs_clean.shape[0] > 100000:
                # 24-hour full day data has ticks every hour (36000 steps at 10Hz)
                # Dynamically calculate ticks, only rounding up to the next hour if at least 90% of its steps are present
                steps_per_tick = 36000 * (ticks_every if ticks_every is not None else 1)
                fractional_ticks = obs_clean.shape[0] / steps_per_tick
                whole_ticks = int(obs_clean.shape[0] // steps_per_tick)
                remainder = fractional_ticks - whole_ticks
                
                if remainder >= 0.9:
                    max_index = (whole_ticks + 1) * steps_per_tick
                else:
                    max_index = whole_ticks * steps_per_tick
                    
                tick_indices = np.arange(0, max_index + 1, steps_per_tick)
                tick_labels = tick_indices // 36000
                ax_line.set_xticks(tick_indices)
                ax_line.set_xticklabels(tick_labels)
                if i == feature_length - 1:
                    ax_line.set_xlabel(x_label if x_label is not None else "Time (hours)", fontsize=12)
            else:
                # 30-min data has ticks every minute (600 steps at 10Hz)
                # Dynamically calculate ticks, only rounding up to the next minute if at least 90% of its steps are present
                steps_per_tick = 600 * (ticks_every if ticks_every is not None else 1)
                fractional_ticks = obs_clean.shape[0] / steps_per_tick
                whole_ticks = int(obs_clean.shape[0] // steps_per_tick)
                remainder = fractional_ticks - whole_ticks
                
                if remainder >= 0.9:
                    max_index = (whole_ticks + 1) * steps_per_tick
                else:
                    max_index = whole_ticks * steps_per_tick
                    
                tick_indices = np.arange(0, max_index + 1, steps_per_tick)
                tick_labels = tick_start + (tick_indices // 600)
                ax_line.set_xticks(tick_indices)
                ax_line.set_xticklabels(tick_labels)
                if i == feature_length - 1:
                    ax_line.set_xlabel(x_label if x_label is not None else "Time (mins)", fontsize=12)
        else:
            if i == feature_length - 1:
                ax_line.set_xlabel(x_label if x_label is not None else "Time Step (Index)", fontsize=12)

        if legend_idx is not None and i == legend_idx:
            ax_line.legend(frameon=True, facecolor="white", edgecolor="lightgray", fontsize=10, loc="lower right")

        # ----------------------------------------------------
        # COLUMN B: CORRELATION SCATTER PLOT
        # ----------------------------------------------------
        ax_scat.grid(True, linestyle=":", color="lightgray")
        ax_scat.scatter(obs_clean[:, i], pred_clean[:, i], color='#F19D52', s=2, rasterized=True)
        
        # Calculate 1:1 Identity reference line
        min_val = min(obs_clean[:, i].min(), pred_clean[:, i].min())
        max_val = max(obs_clean[:, i].max(), pred_clean[:, i].max())
        buffer = 0.05 * (max_val - min_val)
        
        ax_scat.plot([min_val, max_val], [min_val, max_val], color='#5D90BF', linestyle=':', linewidth=1.2)
        ax_scat.set_xlim(min_val - buffer, max_val + buffer)
        ax_scat.set_ylim(min_val - buffer, max_val + buffer)
        
        # Display pre-calculated NSE metric box
        nse_val = metrics_dict['nse'][i]
        box_style = dict(facecolor='white', edgecolor='lightgray', boxstyle='round,pad=0.3')
        ax_scat.text(
            0.95, 0.05, f"$NSE = {nse_val:.4f}$", 
            transform=ax_scat.transAxes, verticalalignment='bottom', 
            horizontalalignment='right', bbox=box_style, fontsize=10
        )
        
        if i == 0:
            ax_scat.set_title("B", fontsize=14, fontweight='normal')
        if i == feature_length - 1:
            ax_scat.set_xlabel(obs_label, fontsize=12)
            
        # Hide numerical y-axis labels to avoid overlaps, but keep ticks
        ax_scat.yaxis.set_tick_params(labelleft=False)
        ax_scat.set_ylabel("")

        # ----------------------------------------------------
        # COLUMN C: PDF HISTOGRAM INTERSECTION OVERLAY
        # ----------------------------------------------------
        ax_dist.grid(True, linestyle=":", color="lightgray")
        
        # Globally normalize this specific feature for plotting
        range_val = max_val - min_val if max_val != min_val else 1.0
        obs_normalized = (obs_clean[:, i] - min_val) / range_val
        pred_normalized = (pred_clean[:, i] - min_val) / range_val
        
        bin_edges = np.linspace(0.0, 1.0, bins + 1)
        # Increased transparency (alpha=0.7) to make distributions bold and clear
        pdf_obs, _, _ = ax_dist.hist(obs_normalized, bins=bin_edges, density=True, color='#5D90BF', alpha=0.7, label=obs_label, rasterized=True)
        pdf_pred, _, _ = ax_dist.hist(pred_normalized, bins=bin_edges, density=True, color='#F19D52', alpha=0.7, label='Pred', rasterized=True)
        
        # Shade the intersection region (Observed & Predicted overlap)
        ax_dist.bar(
            bin_edges[:-1], np.minimum(pdf_obs, pdf_pred), 
            width=1.0/bins, align='edge', color='#CE8644', alpha=0.9, rasterized=True
        )
        
        # Display pre-calculated D_KL metric box
        kl_val = metrics_dict['D_KL'][i]
        ax_dist.text(
            0.95, 0.95, f"$D_{{KL}} = {kl_val:.4f}$", 
            transform=ax_dist.transAxes, verticalalignment='top', 
            horizontalalignment='right', bbox=box_style, fontsize=10
        )
        
        if i == 0:
            ax_dist.set_title("C", fontsize=14, fontweight='normal')
        if i == feature_length - 1:
            ax_dist.set_xlabel("Scaled Values", fontsize=12)
            
        # Move y-axis ticks and labels to the right side to avoid overlapping text
        ax_dist.yaxis.tick_right()
        ax_dist.yaxis.set_label_position("right")
        ax_dist.set_ylabel("Density", fontsize=10)

    plt.tight_layout()
    
    if save_path is not None:
        # Group grid, lines, and transparent patches into a single raster layer for correct EPS blending
        for ax in fig.axes:
            ax.set_rasterization_zorder(2.5)
            
        path = Path(save_path)
        fig.savefig(path, dpi=PLOT_DPI_PDF, bbox_inches='tight')
        
        # Save matching vector EPS file
        eps_path = path.with_suffix('.eps')
        fig.savefig(eps_path, dpi=PLOT_DPI_EPS, bbox_inches='tight')
        print(f"Panel plots successfully saved to: {path.name} & {eps_path.name}")
        
    return fig


def plot_lorenz_3d_figure(
    preds_list: list,
    obs_list: list,
    save_path: str = None,
    metrics_list: list = None
) -> plt.Figure:
    """
    Plots a high-resolution 3D trajectory plot of predictions vs. observations
    for three different prediction horizons (1, 5, 10) side-by-side,
    matching strict publication-grade vector figure guidelines. Displays quantitative
    metrics on subplots to show performance decay.
    """
    fig = plt.figure(figsize=(18, 6))
    
    PHs = ['1', '5', '10']
    plot_labels = ['A', 'B', 'C']  # Non-bold column names: A, B, C

    for i in range(3):
        ax = fig.add_subplot(1, 3, i + 1, projection='3d')
        
        pred_np = tensor_to_numpy(preds_list[i])
        obs_np = tensor_to_numpy(obs_list[i])

        # Remove standard dark gray background for a clean publication look
        ax.xaxis.pane.fill = False
        ax.yaxis.pane.fill = False
        ax.zaxis.pane.fill = False
        
        # Grid lines style
        ax.xaxis._axinfo["grid"]['color'] = 'lightgray'
        ax.xaxis._axinfo["grid"]['linestyle'] = ':'
        ax.yaxis._axinfo["grid"]['color'] = 'lightgray'
        ax.yaxis._axinfo["grid"]['linestyle'] = ':'
        ax.zaxis._axinfo["grid"]['color'] = 'lightgray'
        ax.zaxis._axinfo["grid"]['linestyle'] = ':'

        # Plot trajectories with high-contrast palette colors
        ax.plot(obs_np[:, 0], obs_np[:, 1], obs_np[:, 2], label='Observed', color='#5D90BF', linewidth=0.75, linestyle='--')
        ax.plot(pred_np[:, 0], pred_np[:, 1], pred_np[:, 2], label='Predictions', color='#F19D52', linewidth=0.75)

        # Set labels with clean formatting
        ax.set_xlabel("X Axis", fontsize=10, labelpad=5)
        ax.set_ylabel("Y Axis", fontsize=10, labelpad=5)
        ax.set_zlabel("Z Axis", fontsize=10, labelpad=5)
        
        # Subplot Title formatting
        ax.set_title(f"{plot_labels[i]} ($P_H = {PHs[i]}$)", fontsize=14, fontweight='normal', pad=10)
        
        if metrics_list is not None and i < len(metrics_list):
            m = metrics_list[i]
            avg_nse = np.mean(m['nse'])
            avg_rmse = np.mean(m['rmse'])
            avg_kl = np.mean(m['D_KL'])
            text_str = f"$\\overline{{\\mathrm{{NSE}}}} = {avg_nse:.3f}$\n$\\overline{{\\mathrm{{RMSE}}}} = {avg_rmse:.3f}$\n$\\overline{{D}}_{{\\mathrm{{KL}}}} = {avg_kl:.3f}$"
            box_style = dict(facecolor='white', edgecolor='lightgray', boxstyle='round,pad=0.4', alpha=0.9)
            ax.text2D(0.05, 0.95, text_str, transform=ax.transAxes, verticalalignment='top', fontsize=12, bbox=box_style)

        # Position the legend perfectly in the first panel
        if i == 0:
            ax.legend(loc='upper right', frameon=True, facecolor='white', edgecolor='lightgray', fontsize=12)

    plt.tight_layout(pad=4.0, w_pad=6.0, rect=[0, 0, 0.90, 1.0])

    if save_path is not None:
        path = Path(save_path)
        fig.savefig(path, dpi=PLOT_DPI_PDF, bbox_inches='tight', pad_inches=0.4)
        
        # Save matching vector EPS file
        eps_path = path.with_suffix('.eps')
        fig.savefig(eps_path, dpi=PLOT_DPI_EPS, bbox_inches='tight', pad_inches=0.4)
        print(f"Lorenz 3D multi-panel plot successfully saved to: {path.name} & {eps_path.name}")
        
    return fig


def plot_high_frequency_split(
    df: pd.DataFrame,
    columns: list,
    split_ratio: float = 0.8,
    save_path: str = None,
    column_names: list = None,
    tick_start: int = 0,
    ticks_every: int = 5,
    legend_idx: int = 0,
    legend_loc: str = 'lower right'
) -> plt.Figure:
    """
    Plots a 2-column multi-panel publication-grade figure:
    - Column A: Time series scaled to minutes (Train vs Test) with vertical dashed split boundary and horizontal mean lines.
    - Column B: Normed probability density distributions of Train and Test distributions with shaded intersection.
    """
    import torch
    num_features = len(columns)
    fig, axes = plt.subplots(num_features, 2, figsize=(15, 3.0 * num_features), gridspec_kw={'width_ratios': [4, 1]})
    
    split_idx = int(len(df) * split_ratio)
    train_df = df.iloc[:split_idx]
    test_df = df.iloc[split_idx:]
    
    epsilon = 1e-10
    bins = 50
    
    display_names = column_names if column_names is not None else columns
    
    for idx, col in enumerate(columns):
        ax_line = axes[idx, 0]
        ax_dist = axes[idx, 1]
        roman_num = get_roman_numeral(idx)
        display_name = display_names[idx]
        
        # ----------------------------------------------------
        # COLUMN A: TIME SERIES SPLIT (Scaled to Minutes)
        # ----------------------------------------------------
        ax_line.grid(True, linestyle=":", color="lightgray")
        
        # Plot continuous series
        ax_line.plot(train_df.index.values, train_df[col].values, color='#5D90BF', label='Train Set (80%)', linewidth=0.4)
        ax_line.plot(test_df.index.values, test_df[col].values, color='#E27D60', label='Test Set (20%)', linewidth=0.4)
        
        # Draw vertical demarcation line
        ax_line.axvline(x=split_idx, color='black', linestyle='--', linewidth=1.0)
        
        # Draw training and testing set mean horizontal dashed lines spanning only their respective sets
        train_mean = train_df[col].mean()
        test_mean = test_df[col].mean()
        ax_line.hlines(y=train_mean, xmin=train_df.index[0], xmax=train_df.index[-1], color='#5D90BF', linestyle='--', linewidth=0.9, alpha=0.9, rasterized=True)
        ax_line.hlines(y=test_mean, xmin=test_df.index[0], xmax=test_df.index[-1], color='#E27D60', linestyle='--', linewidth=0.9, alpha=0.9, rasterized=True)
        
        ax_line.set_ylabel(f"{roman_num}. {display_name}", fontsize=14, fontweight='normal')
        
        # Set tick scaling to minutes: 1 minute = 600 steps at 10Hz
        tick_indices = np.arange(0, len(df) + 1, 600 * ticks_every)
        tick_labels = tick_start + (tick_indices // 600)
        ax_line.set_xticks(tick_indices)
        ax_line.set_xticklabels(tick_labels)
        
        if idx == 0:
            ax_line.set_title("A", fontsize=14, fontweight='normal', pad=10)
            
        if idx == legend_idx:
            ax_line.legend(loc=legend_loc, frameon=True, facecolor='white', edgecolor='lightgray', fontsize=10)
            
        if idx == num_features - 1:
            ax_line.set_xlabel("Time (mins)", fontsize=11, fontweight='normal')
            
        # ----------------------------------------------------
        # COLUMN B: DISTRIBUTION DENSITIES (D_KL)
        # ----------------------------------------------------
        ax_dist.grid(True, linestyle=":", color="lightgray")
        
        p_val = train_df[col].dropna().values
        q_val = test_df[col].dropna().values
        
        min_val = min(p_val.min(), q_val.min())
        max_val = max(p_val.max(), q_val.max())
        range_val = max_val - min_val if max_val != min_val else 1.0
        
        p_norm = (p_val - min_val) / range_val
        q_norm = (q_val - min_val) / range_val
        
        bin_edges = np.linspace(0.0, 1.0, bins + 1)
        pdf_train, _, _ = ax_dist.hist(p_norm, bins=bin_edges, density=True, color='#5D90BF', alpha=0.7, label='Train', rasterized=True)
        pdf_test, _, _ = ax_dist.hist(q_norm, bins=bin_edges, density=True, color='#E27D60', alpha=0.7, label='Test', rasterized=True)
        
        # Shade the intersection region (Train & Test distribution overlap)
        ax_dist.bar(
            bin_edges[:-1], np.minimum(pdf_train, pdf_test), 
            width=1.0/bins, align='edge', color='#CE8644', alpha=0.9, rasterized=True
        )
        
        # Calculate D_KL exactly
        p_tensor = torch.tensor(p_val, dtype=torch.float32)
        q_tensor = torch.tensor(q_val, dtype=torch.float32)
        
        t_min = float(min(p_tensor.min(), q_tensor.min()))
        t_max = float(max(p_tensor.max(), q_tensor.max()))
        if t_min == t_max:
            t_max += 1.0
            
        p_hist = torch.histogram(p_tensor, bins=bins, range=(t_min, t_max)).hist
        q_hist = torch.histogram(q_tensor, bins=bins, range=(t_min, t_max)).hist
        
        p_prob = (p_hist / p_hist.sum()) + epsilon
        q_prob = (q_hist / q_hist.sum()) + epsilon
        
        kl = torch.sum(p_prob * torch.log2(p_prob / q_prob))
        d_kl = float(kl.item())
        
        box_style = dict(facecolor='white', edgecolor='lightgray', boxstyle='round,pad=0.3', alpha=0.9)
        ax_dist.text(
            0.95, 0.95, f"$D_{{\\mathrm{{KL}}}} = {d_kl:.4f}$", 
            transform=ax_dist.transAxes, verticalalignment='top', 
            horizontalalignment='right', bbox=box_style, fontsize=9.5
        )
        
        if idx == 0:
            ax_dist.set_title("B", fontsize=14, fontweight='normal', pad=10)
            
        if idx == num_features - 1:
            ax_dist.set_xlabel("Scaled Values", fontsize=11, fontweight='normal')
            
        ax_dist.yaxis.tick_right()
        ax_dist.yaxis.set_label_position("right")
        ax_dist.set_ylabel("Density", fontsize=9, fontweight='normal')
        
    plt.tight_layout()
    
    if save_path is not None:
        # Group grid, lines, and transparent patches into a single raster layer for correct EPS blending
        for ax in fig.axes:
            ax.set_rasterization_zorder(2.5)
            
        path = Path(save_path)
        fig.savefig(path, dpi=PLOT_DPI_PDF, bbox_inches='tight')
        eps_path = path.with_suffix('.eps')
        fig.savefig(eps_path, dpi=PLOT_DPI_EPS, bbox_inches='tight')
        print(f"High-frequency split plot successfully saved to: {path.name} & {eps_path.name}")
        
    return fig


def plot_multimodel_comparison_figure(
    obs: np.ndarray,
    predictions: list,
    model_names: list,
    column_names: list,
    save_path: str = None,
    tick_start: int = 24,
    ticks_every: int = 1
) -> plt.Figure:
    """
    Plots a multi-model comparison panel matching exact manuscript specifications:
    - Column A: Observed vs. predictions from multiple models (all lines plotted on the same axes).
    - Column B: Scatter plots of Observed (X-axis) vs. Predictions (Y-axis) for all models in different colors, with a diagonal y=x line.
    - Column C: Bar chart comparing the RMSE values of the different models.
    Columns B & C form perfect squares. Row labels scale directly using Roman numerals with correct geoscientific units.
    """
    obs_np = tensor_to_numpy(obs)
    preds_np = [tensor_to_numpy(p) for p in predictions]

    # Harmonious, high-contrast, professional colors for up to 8 models
    colors = [
        '#1f77b4',  # Muted Blue
        '#ff7f0e',  # Muted Orange
        '#2ca02c',  # Muted Green
        '#d62728',  # Muted Red
        '#9467bd',  # Muted Purple
        '#8c564b',  # Muted Brown
        '#e377c2',  # Muted Pink
        '#7f7f7f'   # Muted Gray
    ]

    feature_length = obs_np.shape[-1]
    
    # Setup the figure and axes using standard subplots to avoid any custom gaps
    fig, axes = plt.subplots(
        feature_length, 3,
        figsize=(18, 3 * feature_length),
        gridspec_kw={'width_ratios': [4, 1, 1]}
    )

    for i in range(feature_length):
        ax_line = axes[i, 0] if feature_length > 1 else axes[0]
        ax_scat = axes[i, 1] if feature_length > 1 else axes[1]
        ax_bar = axes[i, 2] if feature_length > 1 else axes[2]

        roman_num = get_roman_numeral(i)

        # ----------------------------------------------------
        # COLUMN A: MULTI-MODEL TIME SERIES LINE OVERLAY
        # ----------------------------------------------------
        ax_line.grid(True, linestyle=":", color="lightgray")
        
        # Plot observed in thin dashed grey/black to distinguish from gridlines
        ax_line.plot(obs_np[:, i], label='Observed', color='dimgrey', linestyle='--', linewidth=0.9, alpha=0.8, rasterized=True)
        
        # Plot each model prediction
        for m_idx, pred_np in enumerate(preds_np):
            ax_line.plot(pred_np[:, i], label=model_names[m_idx], color=colors[m_idx % len(colors)], linewidth=0.6, alpha=0.8, rasterized=True)
        
        ax_line.set_ylabel(f"{roman_num}. {column_names[i]}", fontsize=14, fontweight='normal')
        
        if i == 0:
            ax_line.set_title("A", fontsize=14, fontweight='normal', pad=10)
            
        is_temp_row = (i == 2) or (i < len(column_names) and "temp" in column_names[i].lower())
        
        if is_temp_row:
            # Only set x-limit on the Temperature row to extend it for the legend, letting Matplotlib handle left padding
            ax_line.set_xlim(right=obs_np.shape[0] * 1.30)
            ax_line.legend(frameon=True, facecolor='white', edgecolor='lightgray', fontsize=14, loc='upper right')
            
        if i == feature_length - 1:
            ax_line.set_xlabel("Time (mins)", fontsize=14, fontweight='normal')
            
        # Dynamically calculate the ticks to span up to the nearest minute boundary (only rounding up if above 0.9 remainder)
        steps_per_tick = 600 * ticks_every
        fractional_ticks = obs_np.shape[0] / steps_per_tick
        whole_ticks = int(obs_np.shape[0] // steps_per_tick)
        remainder = fractional_ticks - whole_ticks
        
        if remainder >= 0.9:
            max_index = (whole_ticks + 1) * steps_per_tick
        else:
            max_index = whole_ticks * steps_per_tick
            
        tick_indices = np.arange(0, max_index + 1, steps_per_tick)
        tick_labels = tick_start + (tick_indices // 600)
        ax_line.set_xticks(tick_indices)
        ax_line.set_xticklabels(tick_labels)
        ax_line.tick_params(axis='both', labelsize=12)

        # ----------------------------------------------------
        # COLUMN B: CORRELATION SCATTER OVERLAY
        # ----------------------------------------------------
        ax_scat.grid(True, linestyle=":", color="lightgray")
        
        # Plot scatter for each model
        for m_idx, pred_np in enumerate(preds_np):
            ax_scat.scatter(obs_np[:, i], pred_np[:, i], color=colors[m_idx % len(colors)], s=2, alpha=0.6, rasterized=True)
            
        # 1:1 Identity reference line (solid line as requested)
        min_val = min(obs_np[:, i].min(), min(p[:, i].min() for p in preds_np))
        max_val = max(obs_np[:, i].max(), max(p[:, i].max() for p in preds_np))
        buffer = 0.05 * (max_val - min_val) if max_val != min_val else 0.1
        
        ax_scat.plot([min_val, max_val], [min_val, max_val], color='dimgrey', linestyle='-', linewidth=1.0, alpha=0.8, rasterized=True)
        ax_scat.set_xlim(min_val - buffer, max_val + buffer)
        ax_scat.set_ylim(min_val - buffer, max_val + buffer)

        if i == 0:
            ax_scat.set_title("B", fontsize=14, fontweight='normal', pad=10)
            
        if i == feature_length - 1:
            ax_scat.set_xlabel("Observed", fontsize=14, fontweight='normal')

        # Hide numerical y-axis labels to avoid overlaps
        ax_scat.yaxis.set_tick_params(labelleft=False)
        ax_scat.tick_params(axis='x', labelsize=12)

        # ----------------------------------------------------
        # COLUMN C: RMSE BAR CHART COMPARISON
        # ----------------------------------------------------
        ax_bar.grid(True, linestyle=":", color="lightgray")
        
        rmse_values = []
        for pred_np in preds_np:
            rmse_val = np.sqrt(np.mean((pred_np[:, i] - obs_np[:, i]) ** 2))
            rmse_values.append(rmse_val)
            
        for idx in range(len(model_names)):
            ax_bar.bar(
                idx, 
                rmse_values[idx], 
                color=colors[idx % len(colors)],
                label=model_names[idx],
                edgecolor='none',
                width=0.6
            )
        
        ax_bar.set_xticks(range(len(model_names)))
        if i == feature_length - 1:
            ax_bar.set_xticklabels(model_names, rotation=90, fontsize=12)
        else:
            ax_bar.set_xticklabels([])
            
        # Move y-axis ticks and labels to the right side
        ax_bar.yaxis.tick_right()
        ax_bar.yaxis.set_label_position("right")
        ax_bar.tick_params(axis='y', labelsize=12)
        
        if i == 0:
            ax_bar.set_title("C", fontsize=14, fontweight='normal', pad=10)

    plt.tight_layout()

    if save_path is not None:
        # Group grid, lines, and transparent patches into a single raster layer for correct EPS blending
        for ax in fig.axes:
            ax.set_rasterization_zorder(2.5)
            
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=PLOT_DPI_PDF, bbox_inches='tight')
        
        # Save matching vector EPS file
        eps_path = path.with_suffix('.eps')
        fig.savefig(eps_path, dpi=PLOT_DPI_EPS, bbox_inches='tight')
        print(f"Flagship multi-model comparison plot successfully saved to: {path.name} & {eps_path.name}")
        
    return fig


def plot_error_analysis_heatmaps(
    comparison_matrix: torch.Tensor,
    HL: list,
    PH: list,
    column_names: list,
    save_dir: str = None
) -> tuple:
    """
    Generates three publication-grade grid visualizations for error analysis:
    1. Average RMSE plot (1x1 heatmap with 'Reds' colormap)
    2. Average RMSE, NSE, and D_KL (1x3 plot, 'Reds' for RMSE/D_KL and 'Reds_r' for NSE)
    3. Metrics x Variable (3x7 plot, rows = metrics, columns = variables)
    
    All plots use the Reds-based colormap where lighter shades show better performance,
    with Sequence Length (N) on x-axis, no gridlines, no internal cell values, and no colorbar labels.
    """
    comparison_np = tensor_to_numpy(comparison_matrix)  # Shape [len(PH), len(HL), num_features, 4]
    num_features = comparison_np.shape[2]
    
    if save_dir is not None:
        out_dir = Path(save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
    
    # Pre-calculate averages across all features
    mean_rmse = np.mean(comparison_np[:, :, :, 0], axis=2)  # [len(PH), len(HL)]
    mean_kl   = np.mean(comparison_np[:, :, :, 1], axis=2)  # [len(PH), len(HL)]
    mean_nse  = np.mean(comparison_np[:, :, :, 2], axis=2)  # [len(PH), len(HL)]
    
    # -------------------------------------------------------------------------
    # PLOT 1: Flagship Average RMSE Heatmap (1x1)
    # -------------------------------------------------------------------------
    fig1, ax = plt.subplots(figsize=(7.5, 6.0))
    ax.grid(False)
    cax = ax.imshow(mean_rmse, cmap='Reds', origin='lower', aspect='auto')
    
    ax.set_xticks(range(len(HL)))
    ax.set_xticklabels(HL, fontsize=12)
    ax.set_yticks(range(len(PH)))
    ax.set_yticklabels(PH, fontsize=12)
    ax.tick_params(axis='both', which='both', bottom=True, left=True, length=4, width=1)
    
    ax.set_xlabel("Sequence Length (N)", fontsize=14, labelpad=8)
    ax.set_ylabel(r"Prediction Horizon ($P_H$)", fontsize=14, labelpad=8)
    ax.set_title("Mean RMSE", fontsize=14, fontweight='normal', pad=12)
    
    cbar1 = fig1.colorbar(cax, ax=ax)
    cbar1.ax.tick_params(labelsize=12)
            
    fig1.tight_layout()
    if save_dir is not None:
        fig1.savefig(out_dir / "average_rmse_heatmap.pdf", dpi=PLOT_DPI_PDF, bbox_inches='tight')
        fig1.savefig(out_dir / "average_rmse_heatmap.eps", dpi=PLOT_DPI_EPS, bbox_inches='tight')

    # -------------------------------------------------------------------------
    # PLOT 2: Average RMSE, NSE, and D_KL Heatmaps (1x3)
    # -------------------------------------------------------------------------
    fig2, axes = plt.subplots(1, 3, figsize=(18, 5.2))
    metrics_data = [mean_rmse, mean_nse, mean_kl]
    metrics_titles = ["A. Mean RMSE", "B. Mean NSE", r"C. Mean $D_{\mathrm{KL}}$"]
    metrics_cmaps = ["Reds", "Reds_r", "Reds"]  # Reds_r for NSE since higher is better (making higher/better values lighter)
    
    for m_idx in range(3):
        ax = axes[m_idx]
        ax.grid(False)
        grid_data = metrics_data[m_idx]
        cmap = metrics_cmaps[m_idx]
        
        cax = ax.imshow(grid_data, cmap=cmap, origin='lower', aspect='auto')
        
        ax.set_xticks(range(len(HL)))
        ax.set_xticklabels(HL, fontsize=12)
        ax.set_yticks(range(len(PH)))
        ax.set_yticklabels(PH, fontsize=12)
        ax.tick_params(axis='both', which='both', bottom=True, left=True, length=4, width=1)
        
        # Center the x-label dynamically under the middle plot
        if m_idx == 1:
            ax.set_xlabel("Sequence Length (N)", fontsize=14, labelpad=8)
        else:
            ax.set_xlabel("")
            
        if m_idx == 0:
            ax.set_ylabel(r"Prediction Horizon ($P_H$)", fontsize=14, labelpad=5)
            
        ax.set_title(metrics_titles[m_idx], fontsize=14, fontweight='normal', pad=10)
        cbar = fig2.colorbar(cax, ax=ax)
        cbar.ax.tick_params(labelsize=12)
                
    fig2.tight_layout()
    if save_dir is not None:
        fig2.savefig(out_dir / "average_metrics_1x3_grid.pdf", dpi=PLOT_DPI_PDF, bbox_inches='tight')
        fig2.savefig(out_dir / "average_metrics_1x3_grid.eps", dpi=PLOT_DPI_EPS, bbox_inches='tight')

    # -------------------------------------------------------------------------
    # PLOT 3: Metrics x Variable Heatmap Grid (3x7)
    # -------------------------------------------------------------------------
    fig3, axes = plt.subplots(3, 7, figsize=(24, 8.5))
    row_titles = ["RMSE", "NSE", r"$D_{\mathrm{KL}}$"]
    row_cmaps = ["Reds", "Reds_r", "Reds"]
    
    # Map the plotting row index 'r' to the actual metric index
    # comparison_matrix order -> 0: RMSE, 1: D_KL, 2: NSE, 3: MAE
    metric_indices = [0, 2, 1]

    for r in range(3):
        cmap = row_cmaps[r]
        metric_idx = metric_indices[r]
        for c in range(num_features):
            ax = axes[r, c]
            ax.grid(False)
            cell_data = comparison_np[:, :, c, metric_idx]
            
            cax = ax.imshow(cell_data, cmap=cmap, origin='lower', aspect='auto')
            
            ax.set_xticks(range(len(HL)))
            if r == 2:
                ax.set_xticklabels(HL, fontsize=12)
            else:
                ax.set_xticklabels([])
                
            ax.set_yticks(range(len(PH)))
            if c == 0:
                ax.set_yticklabels(PH, fontsize=12)
            else:
                ax.set_yticklabels([])
                
            ax.tick_params(axis='both', which='both', bottom=True, left=True, length=4, width=1)
            
            # Center the x-label dynamically under the middle column on the bottom row
            if r == 2 and c == 3:
                ax.set_xlabel("Sequence Length (N)", fontsize=14, labelpad=8)
            else:
                ax.set_xlabel("")
                
            if c == 0:
                if r == 1:
                    ax.set_ylabel(f"Prediction Horizon ($P_H$)\n{row_titles[r]}", fontsize=14, labelpad=8)
                else:
                    ax.set_ylabel(f"{row_titles[r]}", fontsize=14, labelpad=8)
                
            # Column headers (feature names) on the top row
            if r == 0:
                ax.set_title(column_names[c], fontsize=14, fontweight='normal', pad=12)
                
            cbar = fig3.colorbar(cax, ax=ax)
            cbar.ax.tick_params(labelsize=12)
                    
    fig3.tight_layout()
    if save_dir is not None:
        fig3.savefig(out_dir / "metrics_x_variables_3x7_grid.pdf", dpi=PLOT_DPI_PDF, bbox_inches='tight')
        fig3.savefig(out_dir / "metrics_x_variables_3x7_grid.eps", dpi=PLOT_DPI_EPS, bbox_inches='tight')

    return fig1, fig2, fig3


def plot_annual_metric_comparison(
    months_list: list,
    rmse_list: list,
    nse_list: list,
    kl_list: list,
    save_path: str = None,
    column_names: list = None,
    plot_type: str = "individual"
) -> plt.Figure:
    """
    Generates a publication-grade vertical bar chart grid:
    - average: 1x3 grid showing averages across features.
    - individual: Nx3 grid showing individual feature metrics.
    - both: (N+1)x3 grid showing individual metrics followed by averages.
    """
    # 1. Resolve dimensions
    rmse_np = tensor_to_numpy(rmse_list)
    num_features = rmse_np.shape[1] if len(rmse_np.shape) > 1 else 1

    if plot_type == "average":
        nrows = 1
    elif plot_type == "individual":
        nrows = num_features
    elif plot_type == "both":
        nrows = num_features + 1
    else:
        raise ValueError(f"Unknown plot_type: {plot_type}")

    fig_height = 2.5 * nrows
    fig, axes = plt.subplots(nrows, 3, figsize=(18, fig_height), squeeze=False)
    y_pos = np.arange(len(months_list))

    month_map = {
        "01": "Jan", "02": "Feb", "03": "Mar", "04": "Apr",
        "05": "May", "06": "Jun", "07": "Jul", "08": "Aug",
        "09": "Sep", "10": "Oct", "11": "Nov", "12": "Dec"
    }
    formatted_months = []
    for m in months_list:
        parts = m.split("-")
        if len(parts) >= 2:
            formatted_months.append(month_map.get(parts[1], m))
        else:
            formatted_months.append(m)

    colors = ["#5D90BF", "#E27D60", "#C38D9E"]
    metrics_titles = ["RMSE", "NSE", r"$D_{\mathrm{KL}}$"]
    plot_labels = ["A", "B", "C"]

    for r in range(nrows):
        # 2. Extract metrics for the current row
        if plot_type == "average":
            row_rmse = [float(np.mean(tensor_to_numpy(x))) for x in rmse_list]
            row_nse  = [float(np.mean(tensor_to_numpy(x))) for x in nse_list]
            row_kl   = [float(np.mean(tensor_to_numpy(x))) for x in kl_list]
            row_title = "Average"
        elif plot_type == "individual":
            row_rmse = [float(tensor_to_numpy(x)[r]) for x in rmse_list]
            row_nse  = [float(tensor_to_numpy(x)[r]) for x in nse_list]
            row_kl   = [float(tensor_to_numpy(x)[r]) for x in kl_list]
            row_title = column_names[r] if column_names is not None else f"Feature {r+1}"
        elif plot_type == "both":
            if r < num_features:
                row_rmse = [float(tensor_to_numpy(x)[r]) for x in rmse_list]
                row_nse  = [float(tensor_to_numpy(x)[r]) for x in nse_list]
                row_kl   = [float(tensor_to_numpy(x)[r]) for x in kl_list]
                row_title = column_names[r] if column_names is not None else f"Feature {r+1}"
            else:
                row_rmse = [float(np.mean(tensor_to_numpy(x))) for x in rmse_list]
                row_nse  = [float(np.mean(tensor_to_numpy(x))) for x in nse_list]
                row_kl   = [float(np.mean(tensor_to_numpy(x))) for x in kl_list]
                row_title = "Average"

        row_data = [row_rmse, row_nse, row_kl]

        for c in range(3):
            ax = axes[r, c]
            ax.grid(True, linestyle=":", color="lightgray")
            
            # Plot vertical bars
            ax.bar(y_pos, row_data[c], color=colors[c], edgecolor="none", width=0.6)
            
            if len(months_list) > 12:
                # Alternate ticks (0, 2, 4...)
                ax.set_xticks(y_pos[::2])
            else:
                ax.set_xticks(y_pos)
            
            # Show month labels only on the bottom row
            if r == nrows - 1:
                if len(months_list) > 12:
                    ax.set_xticklabels([formatted_months[k] for k in range(0, len(formatted_months), 2)], fontsize=12, rotation=45)
                else:
                    ax.set_xticklabels(formatted_months, fontsize=12, rotation=45)
                ax.tick_params(axis='x', which='both', bottom=True, length=4, width=1, labelbottom=True, labelsize=12)
            else:
                ax.set_xticklabels([])
                ax.tick_params(axis='x', which='both', bottom=True, length=4, width=1, labelbottom=False)

            # Label the left column's y-axis with the row's feature/average title
            if c == 0:
                fw = 'normal'
                if row_title != "Average":
                    roman_num = get_roman_numeral(r)
                    display_title = f"{roman_num}. {row_title}"
                else:
                    display_title = row_title
                ax.set_ylabel(display_title, fontsize=14, fontweight=fw, labelpad=10)

            # Title on the first row
            if r == 0:
                ax.set_title(f"{plot_labels[c]}. {metrics_titles[c]}", fontsize=14, fontweight='normal', pad=10)
            
            ax.tick_params(axis='y', labelsize=12)

    fig.tight_layout()
    
    if save_path is not None:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=PLOT_DPI_PDF, bbox_inches='tight')
        
        eps_path = path.with_suffix('.eps')
        fig.savefig(eps_path, dpi=PLOT_DPI_EPS, bbox_inches='tight')
        print(f"Metric comparison charts ({plot_type}) successfully saved to: {path.name} & {eps_path.name}")
    
    return fig


def estimate_mutual_information(x, y, bins: int = 50) -> float:
    """
    Computes Shannon Mutual Information between two continuous variables:
    I(X, Y) = H(X) + H(Y) - H(X, Y)
    using standard 2D histogram binning.
    """
    # Remove NaN values safely
    mask = ~np.isnan(x) & ~np.isnan(y)
    x_c, y_c = x[mask], y[mask]
    if len(x_c) == 0:
        return 0.0
        
    epsilon = 1e-10
    
    # 1. 1D Histograms
    p_x, _ = np.histogram(x_c, bins=bins, density=False)
    p_y, _ = np.histogram(y_c, bins=bins, density=False)
    
    p_x = p_x / p_x.sum() + epsilon
    p_y = p_y / p_y.sum() + epsilon
    
    # Calculate 1D Entropies
    h_x = -np.sum(p_x * np.log2(p_x))
    h_y = -np.sum(p_y * np.log2(p_y))
    
    # 2. 2D Joint Histogram
    p_xy, _, _ = np.histogram2d(x_c, y_c, bins=bins)
    p_xy = p_xy / p_xy.sum() + epsilon
    
    # Calculate 2D Joint Entropy
    h_xy = -np.sum(p_xy * np.log2(p_xy))
    
    # I(X; Y) = H(X) + H(Y) - H(X, Y)
    mi = h_x + h_y - h_xy
    return max(0.0, mi)


def plot_pairwise_scatter_matrix(
    data,
    column_names: list = None,
    bins: int = 50,
    save_path: str = None
) -> plt.Figure:
    """
    Generates a publication-grade N x N pairwise scatter and histogram matrix.
    Accepts a pandas DataFrame, numpy array, or PyTorch tensor.
    If column_names is None, attempts to extract from DataFrame or uses 'Variable 1, 2, ...'.
    """
    # 1. Parse data into standard numpy array
    if isinstance(data, pd.DataFrame):
        df_cols = list(data.columns)
        values = data.values
    else:
        df_cols = None
        values = tensor_to_numpy(data)
        
    num_features = values.shape[1]
    
    # 2. Resolve column names
    if column_names is None:
        if df_cols is not None:
            column_names = df_cols
        else:
            column_names = [f"Variable {i+1}" for i in range(num_features)]
            
    if len(column_names) != num_features:
        raise ValueError(f"Length of column_names ({len(column_names)}) must match number of features ({num_features})")
        
    fig, axes = plt.subplots(num_features, num_features, figsize=(16, 16))
    if num_features == 1:
        axes = np.array([[axes]])
        
    for i in range(num_features):
        for j in range(num_features):
            ax = axes[i, j]
            ax.grid(True, linestyle=":", color="#EAEAEA")
            
            y_series = values[:, i]
            x_series = values[:, j]
            
            if i == j:
                # Diagonal: Shaded Orange Histogram
                ax.hist(y_series[~np.isnan(y_series)], bins=bins, color='#F19D52', edgecolor='none', alpha=0.9, density=True, rasterized=True)
            else:
                # Off-diagonal: Muted Blue 2D Scatter
                ax.scatter(x_series, y_series, color='#1f77b4', s=0.1, alpha=0.4, rasterized=True)
                
            # Align labels & tick displays strictly
            if i == num_features - 1:
                ax.set_xlabel(column_names[j], fontsize=14)
            else:
                ax.set_xticklabels([])
                
            if j == 0:
                ax.set_ylabel(column_names[i], fontsize=14)
            else:
                ax.set_yticklabels([])
                
    plt.tight_layout()
    
    if save_path is not None:
        # Group grid, lines, and transparent patches into a single raster layer for correct EPS blending
        for ax in fig.axes:
            ax.set_rasterization_zorder(2.5)
            
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=PLOT_DPI_PDF, bbox_inches='tight')
        
        # Save matching EPS
        eps_path = path.with_suffix('.eps')
        fig.savefig(eps_path, dpi=PLOT_DPI_EPS, bbox_inches='tight')
        print(f"Pairwise scatter matrix successfully saved to: {path.name} & {eps_path.name}")
        
    return fig


def compute_lagged_mutual_information(
    data,
    max_lag: int = 100,
    bins: int = 50
) -> np.ndarray:
    """
    Computes an N x N lagged mutual information matrix for a given dataset.
    Accepts a pandas DataFrame, numpy array, or PyTorch tensor.
    """
    if isinstance(data, pd.DataFrame):
        values = data.values
    else:
        values = tensor_to_numpy(data)
        
    num_features = values.shape[1]
    mi_matrix = np.zeros((num_features, num_features, max_lag + 1))
    
    print(f"Computing N x N lagged mutual information matrix for {num_features} features up to {max_lag} lags with {bins} bins...")
    
    for i in range(num_features):
        for j in range(num_features):
            y_series = values[:, i]
            x_series = values[:, j]
            
            for lag in range(max_lag + 1):
                if lag == 0:
                    mi = estimate_mutual_information(x_series, y_series, bins=bins)
                else:
                    mi = estimate_mutual_information(x_series[lag:], y_series[:-lag], bins=bins)
                mi_matrix[i, j, lag] = mi
                
    return mi_matrix


def plot_lagged_mutual_information(
    mi_matrix: np.ndarray,
    column_names: list = None,
    x_tick_scaling: float = 10.0,
    save_path: str = None
) -> plt.Figure:
    """
    Plots a publication-grade N x N lagged mutual information matrix from a precomputed matrix.
    The lag axis is scaled by x_tick_scaling to display lag in physical time units (e.g. seconds).
    If column_names is None, attempts to extract from DataFrame or uses 'Variable 1, 2, ...'.
    """
    num_features = mi_matrix.shape[0]
    max_lag = mi_matrix.shape[2] - 1
    
    # 2. Resolve column names
    if column_names is None:
        column_names = [f"Variable {i+1}" for i in range(num_features)]
            
    if len(column_names) != num_features:
        raise ValueError(f"Length of column_names ({len(column_names)}) must match number of features ({num_features})")
        
    fig, axes = plt.subplots(num_features, num_features, figsize=(16, 16))
    if num_features == 1:
        axes = np.array([[axes]])
        
    for i in range(num_features):
        for j in range(num_features):
            ax = axes[i, j]
            ax.grid(True, linestyle=":", color="#EAEAEA")
            
            lags = list(range(max_lag + 1))
            mi_values = mi_matrix[i, j, :]
                
            # Plot mutual information curve
            # Divide lag indices by x_tick_scaling to convert to physical time (e.g., seconds)
            physical_lags = np.array(lags) / x_tick_scaling
            ax.plot(physical_lags, mi_values, color='#1f77b4', linewidth=1.2)
            ax.tick_params(axis='x', labelsize=12)
            ax.tick_params(axis='y', labelsize=10)
            
            # Format y-axis ticks to cap at 4 decimal places (and remove trailing zeros)
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f"{x:.4f}".rstrip('0').rstrip('.') if x != 0 else "0"))
            
            # Format tick spacing (every 2 seconds)
            ax.set_xticks(np.arange(0, (max_lag / x_tick_scaling) + 0.001, 2.0))
            
            if i == num_features - 1:
                ax.set_xlabel(column_names[j], fontsize=14)
            else:
                ax.set_xticklabels([])
                
            if j == 0:
                ax.set_ylabel(column_names[i], fontsize=14)
                
    # Shared global X and Y axis labels
    fig.text(0.5, 0.01, "Lag (seconds)", ha='center', fontsize=14, fontweight='bold')
    fig.text(0.01, 0.5, "Mutual Information (bits)", va='center', rotation='vertical', fontsize=14, fontweight='bold')
    
    plt.tight_layout(rect=[0.02, 0.02, 0.98, 0.98])
    
    if save_path is not None:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=PLOT_DPI_PDF, bbox_inches='tight')
        
        # Save matching EPS
        eps_path = path.with_suffix('.eps')
        fig.savefig(eps_path, dpi=PLOT_DPI_EPS, bbox_inches='tight')
        print(f"Lagged mutual information matrix successfully saved to: {path.name} & {eps_path.name}")
        
    return fig
