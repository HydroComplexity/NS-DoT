import argparse
import glob
import os
import torch
import numpy as np
from pathlib import Path
from src.utils import calculate_evaluation_metrics
from src.plotting import plot_annual_metric_comparison, plot_joint_evaluation_figure

def replot_pretrained_predictions(month="2024-06-15", bins=100):
    """
    Decoupled task function for generating the predictions overlay figure
    for a specific target month of high-frequency datasets (default: 2024-06-15).
    """
    print("==================================================")
    print(f"TASK: Replot Pretrained Predictions ({month} | Bins: {bins})")
    print("==================================================")

    inference_dir = Path("experiments/HF_pretrained/inference")
    plots_dir = Path("experiments/HF_pretrained/plots")
    
    column_names_HF_latex = [
        r"$\mathrm{CO}_2$ ($\mathrm{mmol/m}^3$)",
        r"$\mathrm{H}_2\mathrm{O}$ ($\mathrm{mmol/m}^3$)",
        r"$\mathrm{Temperature}$ ($^\circ\mathrm{C}$)",
        r"$\mathrm{Pressure}$ ($\mathrm{kPa}$)",
        r"$U$ ($\mathrm{m/s}$)",
        r"$V$ ($\mathrm{m/s}$)",
        r"$W$ ($\mathrm{m/s}$)"
    ]

    month_file = inference_dir / f"{month}_inference.pt"
    if month_file.exists():
        print(f"\n[Predictions] Loading and plotting predictions for: {month}...")
        data = torch.load(month_file, weights_only=False)
        pred_step = data['Predictions']
        truth_step = data['Truth']

        metrics = calculate_evaluation_metrics(pred_step, truth_step, bins=bins)
        plot_path = plots_dir / "prediction_line_scatter_kldiv.pdf"
        
        print(f"[Predictions] Exporting optimized (rasterized) plot to: {plot_path}...")
        plot_joint_evaluation_figure(
            pred_step,
            truth_step,
            column_names_HF_latex,
            metrics,
            save_path=str(plot_path),
            bins=bins,
            tick_start=24,
            ticks_every=1,
            pred_std=None
        )
        print("[Predictions] Success! Predictions plot completed.\n")

        num_buckets = 24  # Customize the number of buckets here
        print(f"[Predictions] Generating intra-day metric comparative bar charts for {month} with {num_buckets} buckets...")
        bucket_labels = []
        bucket_rmse = []
        bucket_nse = []
        bucket_kl = []
        
        bucket_size = len(pred_step) // num_buckets
        
        for h in range(num_buckets):
            start_idx = h * bucket_size
            end_idx = (h + 1) * bucket_size if h < num_buckets - 1 else len(pred_step)
            
            pred_bucket = pred_step[start_idx:end_idx]
            truth_bucket = truth_step[start_idx:end_idx]
            
            if num_buckets == 24:
                bucket_labels.append(str(h))
            else:
                bucket_labels.append(f"B{h+1}")
            
            bucket_metrics = calculate_evaluation_metrics(pred_bucket, truth_bucket, bins=bins)
            bucket_rmse.append(bucket_metrics["rmse"])
            bucket_nse.append(bucket_metrics["nse"])
            bucket_kl.append(bucket_metrics["D_KL"])
            
        bucket_plot_path = plots_dir / f"{month}_{num_buckets}buckets_metrics_comparison.pdf"
        plot_annual_metric_comparison(
            months_list=bucket_labels,
            rmse_list=bucket_rmse,
            nse_list=bucket_nse,
            kl_list=bucket_kl,
            save_path=str(bucket_plot_path),
            column_names=column_names_HF_latex
        )
        print(f"[Predictions] Success! Bucket metrics plot completed at {bucket_plot_path}.\n")
    else:
        print(f"\n[Predictions] Warning: Could not find inference file for month '{month}' at {month_file.resolve()}\n")

    print("==================================================")


def replot_pretrained_annual(plot_type="individual", bins=100):
    """
    Decoupled task function for loading cached monthly inferences and compiling
    the annual metric comparison grid across 11 months of high-frequency datasets.
    """
    print("==================================================")
    print(f"TASK: Replot Pretrained Annual Grid (Type: '{plot_type}' | Bins: {bins})")
    print("==================================================")

    inference_dir = Path("experiments/HF_pretrained/inference")
    plots_dir = Path("experiments/HF_pretrained/plots")
    
    pt_files = sorted(glob.glob(str(inference_dir / "*_inference.pt")))
    if not pt_files:
        print(f"Error: No monthly inference files found under {inference_dir.resolve()}")
        return

    column_names_HF_latex = [
        r"$\mathrm{CO}_2$ ($\mathrm{mmol/m}^3$)",
        r"$\mathrm{H}_2\mathrm{O}$ ($\mathrm{mmol/m}^3$)",
        r"$\mathrm{Temperature}$ ($^\circ\mathrm{C}$)",
        r"$\mathrm{Pressure}$ ($\mathrm{kPa}$)",
        r"$U$ ($\mathrm{m/s}$)",
        r"$V$ ($\mathrm{m/s}$)",
        r"$W$ ($\mathrm{m/s}$)"
    ]

    print("\n[Annual] Loading monthly files to evaluate annual statistics...")
    months_list = []
    rmse_list = []
    nse_list = []
    kl_list = []

    for pt_file in pt_files:
        file_name = Path(pt_file).name
        month_str = file_name.replace("_inference.pt", "")
        print(f"  - Loading metrics for: {month_str}...")

        data = torch.load(pt_file, weights_only=False)
        pred_step = data['Predictions']
        truth_step = data['Truth']

        metrics = calculate_evaluation_metrics(pred_step, truth_step, bins=bins)
        months_list.append(month_str)
        rmse_list.append(metrics["rmse"])
        nse_list.append(metrics["nse"])
        kl_list.append(metrics["D_KL"])

    print(f"\n[Annual] Generating comparative grid chart (plot_type='{plot_type}')...")
    annual_plot_path = plots_dir / "annual_metrics_comparison.pdf"
    
    plot_annual_metric_comparison(
        months_list=months_list,
        rmse_list=rmse_list,
        nse_list=nse_list,
        kl_list=kl_list,
        save_path=str(annual_plot_path),
        column_names=column_names_HF_latex,
        plot_type=plot_type
    )
    print("[Annual] Success! Annual grid plot completed.\n")
    print("==================================================")


def replot_comparison_experiment(folder_path=None):
    """
    Decoupled task function for loading a completed comparison run's predictions
    and regenerating the multi-model comparison plot and metrics CSV.
    """
    print("==================================================")
    print("TASK: Replot Comparison Experiment")
    print("==================================================")

    if folder_path is None:
        # Search for the latest run under experiments/comparison
        run_dir = Path("experiments/comparison")
        if not run_dir.exists():
            print("Error: experiments/comparison directory does not exist yet. Please run the experiment first.")
            return
        runs = sorted(list(run_dir.glob("2*")))  # Folders starting with datetime pattern
        if not runs:
            print("Error: No existing comparison run folders found under experiments/comparison")
            return
        folder_path = runs[-1]
        print(f"No folder specified. Using the latest run folder: {folder_path.resolve()}")
    else:
        folder_path = Path(folder_path)
        if not folder_path.exists():
            print(f"Error: Specified folder path does not exist: {folder_path.resolve()}")
            return

    model_dirs = [d for d in folder_path.iterdir() if d.is_dir() and (d / "test_preds.pt").exists()]
    if not model_dirs:
        print(f"Error: No valid model subdirectories with test_preds.pt found in {folder_path.resolve()}")
        return

    print(f"\n[Comparison] Found {len(model_dirs)} models to compare.")
    
    all_predictions = []
    model_names = []
    observed_truth = None

    # Sort by specific model order
    preferred_order = [
        "Transformer",
        "NS Transformer",
        "DoT",
        "NS DoT",
        "Flat NS DoT"
    ]
    
    def sort_key(d):
        name = d.name.replace("_", " ")
        return preferred_order.index(name) if name in preferred_order else len(preferred_order)

    for m_dir in sorted(model_dirs, key=sort_key):
        model_name = m_dir.name.replace("_", " ")
        print(f"  - Loading predictions for: {model_name}")
        pred = torch.load(str(m_dir / "test_preds.pt"), map_location="cpu", weights_only=False)
        truth = torch.load(str(m_dir / "test_truths.pt"), map_location="cpu", weights_only=False)
        
        all_predictions.append(pred)
        model_names.append(model_name)
        if observed_truth is None:
            observed_truth = truth

    column_names_HF_latex = [
        r"$\mathrm{CO}_2$ ($\mathrm{mmol/m}^3$)",
        r"$\mathrm{H}_2\mathrm{O}$ ($\mathrm{mmol/m}^3$)",
        r"$\mathrm{Temperature}$ ($^\circ\mathrm{C}$)",
        r"$\mathrm{Pressure}$ ($\mathrm{kPa}$)",
        r"$U$ ($\mathrm{m/s}$)",
        r"$V$ ($\mathrm{m/s}$)",
        r"$W$ ($\mathrm{m/s}$)"
    ]

    from src.plotting import plot_multimodel_comparison_figure
    import pandas as pd
    
    comparison_plot_dir = folder_path / "comparison_plot"
    comparison_plot_dir.mkdir(parents=True, exist_ok=True)
    comparison_plot_path = comparison_plot_dir / "multimodel_comparison.pdf"
    
    print(f"\n[Comparison] Regenerating multi-model comparison plot at {comparison_plot_path}...")
    plot_multimodel_comparison_figure(
        observed_truth,
        all_predictions,
        model_names,
        column_names_HF_latex,
        save_path=str(comparison_plot_path),
        tick_start=24,
        ticks_every=1
    )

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
            
    metrics_df = pd.DataFrame(csv_rows)
    csv_save_path = folder_path / "model_metrics_comparison.csv"
    metrics_df.to_csv(csv_save_path, index=False)
    print(f"[Comparison] Regenerated model comparison metrics table to: {csv_save_path}")
    print("[Comparison] Success! Replotted successfully.\n")
    print("==================================================")


def replot_error_analysis(folder_path=None):
    """
    Decoupled task function for loading a completed error analysis run's comparison matrix
    and regenerating its heatmap plots without running any model training.
    """
    print("==================================================")
    print("TASK: Replot Error Analysis (HL vs PH Heatmaps)")
    print("==================================================")

    if folder_path is None:
        # Search for the latest run under experiments/hl_vs_ph
        run_dir = Path("experiments/hl_vs_ph")
        if not run_dir.exists():
            print("Error: experiments/hl_vs_ph directory does not exist yet. Please run the experiment first.")
            return
        runs = sorted(list(run_dir.glob("2*")))  # Folders starting with datetime pattern
        if not runs:
            print("Error: No existing error analysis run folders found under experiments/hl_vs_ph")
            return
        folder_path = runs[-1]
        print(f"No folder specified. Using the latest run folder: {folder_path.resolve()}")
    else:
        folder_path = Path(folder_path)
        if not folder_path.exists():
            print(f"Error: Specified folder path does not exist: {folder_path.resolve()}")
            return

    matrix_file = folder_path / "comparison_matrix.pt"
    if not matrix_file.exists():
        print(f"Error: Could not find comparison_matrix.pt in folder: {folder_path.resolve()}")
        return

    print(f"\n[Error Analysis] Loading comparison matrix from: {matrix_file}...")
    comparison_matrix = torch.load(str(matrix_file), map_location="cpu", weights_only=False)

    HL = [5, 10, 20, 30, 50]
    PH = [5, 10, 20, 30, 50]
    
    column_names_HF_latex = [
        r"$\mathrm{CO}_2$ ($\mathrm{mmol/m}^3$)",
        r"$\mathrm{H}_2\mathrm{O}$ ($\mathrm{mmol/m}^3$)",
        r"$\mathrm{Temperature}$ ($^\circ\mathrm{C}$)",
        r"$\mathrm{Pressure}$ ($\mathrm{kPa}$)",
        r"$U$ ($\mathrm{m/s}$)",
        r"$V$ ($\mathrm{m/s}$)",
        r"$W$ ($\mathrm{m/s}$)"
    ]

    from src.plotting import plot_error_analysis_heatmaps
    plots_dir = folder_path / "error_comparison_plot"
    plots_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Error Analysis] Regenerating heatmaps under: {plots_dir}...")
    plot_error_analysis_heatmaps(
        comparison_matrix,
        HL,
        PH,
        column_names_HF_latex,
        str(plots_dir)
    )
    print("[Error Analysis] Success! Heatmaps replotted successfully.\n")
    print("==================================================")

def replot_exploratory_analysis(folder_path=None):
    """
    Decoupled task function for reloading computed mutual information matrices
    and regenerating the exploratory analysis plots without recalculating MI.
    """
    print("==================================================")
    print("TASK: Replot Exploratory Analysis (Lagged Mutual Information)")
    print("==================================================")

    if folder_path is None:
        folder_path = Path("experiments/exploratory_plots")
    else:
        folder_path = Path(folder_path)

    if not folder_path.exists():
        print(f"Error: Directory {folder_path.resolve()} does not exist.")
        return

    mi_file = folder_path / "lagged_mutual_information_matrix.npy"
    if not mi_file.exists():
        print(f"Error: Could not find precomputed MI matrix at {mi_file.resolve()}")
        return

    print(f"\n[Exploratory] Loading precomputed MI matrix from: {mi_file}")
    mi_matrix = np.load(mi_file)

    num_features = mi_matrix.shape[0]
    
    column_names_HF_latex = [
        r"$\mathrm{CO}_2$ ($\mathrm{mmol/m}^3$)",
        r"$\mathrm{H}_2\mathrm{O}$ ($\mathrm{mmol/m}^3$)",
        r"$\mathrm{Temperature}$ ($^\circ\mathrm{C}$)",
        r"$\mathrm{Pressure}$ ($\mathrm{kPa}$)",
        r"$U$ ($\mathrm{m/s}$)",
        r"$V$ ($\mathrm{m/s}$)",
        r"$W$ ($\mathrm{m/s}$)"
    ][:num_features]

    from src.plotting import plot_lagged_mutual_information
    print(f"[Exploratory] Regenerating Lagged Mutual Information Matrix plot...")
    
    plot_lagged_mutual_information(
        mi_matrix=mi_matrix,
        column_names=column_names_HF_latex,
        x_tick_scaling=10.0,
        save_path=str(folder_path / "lagged_mutual_information_matrix.pdf")
    )
    print(f"[Exploratory] Success! Exploratory plot regenerated under: {folder_path.resolve()}\n")
    print("==================================================")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Manuscript Re-plotting CLI Coordinator")
    parser.add_argument(
        "--task",
        type=str,
        default="all",
        choices=["all", "pretrained_predictions", "pretrained_annual", "comparison", "error_analysis", "exploratory"],
        help="Select which plotting task to run (default: all)"
    )
    parser.add_argument(
        "--plot-type",
        type=str,
        default="individual",
        choices=["individual", "average", "both"],
        help="Select layout mode for the annual comparative bar grid (default: individual)"
    )
    parser.add_argument(
        "--month",
        type=str,
        default="2024-06-15",
        help="Specify the target month file to plot for the monthly predictions (default: 2024-06-15)"
    )
    parser.add_argument(
        "--folder",
        type=str,
        default=None,
        help="Specify the folder location of a completed error analysis experiment run (default: None, picks latest)"
    )
    args = parser.parse_args()

    # Bins value for this specific high-frequency experiment
    bins = 100

    # Execute selected tasks
    if args.task == "pretrained_predictions" or args.task == "all":
        replot_pretrained_predictions(month=args.month, bins=bins)
    if args.task == "pretrained_annual" or args.task == "all":
        replot_pretrained_annual(plot_type=args.plot_type, bins=bins)
    if args.task == "comparison" or args.task == "all":
        replot_comparison_experiment(folder_path=args.folder)
    if args.task == "error_analysis" or args.task == "all":
        replot_error_analysis(folder_path=args.folder)
    if args.task == "exploratory" or args.task == "all":
        replot_exploratory_analysis(folder_path=args.folder)

    print("\nVisuals saved under experiments/")
    print("==================================================")
