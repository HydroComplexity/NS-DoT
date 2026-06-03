# Modular Time Series Forecasting Framework

A high-performance, modular, and publication-ready PyTorch framework for multivariate time-series forecasting. This repository supports **8 distinct model architectures** controlled via simple binary configuration flags, featuring unified data loaders, geoscientific evaluation metrics, and journal-ready multi-panel plotting.

---

## 🌟 Key Features

1. **8 Architectural Configurations**: Dynamically compiled via `configs/model_config.yaml` using binary flags:
   - **Decoder-Only** vs. **Encoder-Decoder (Seq2Seq)**
   - **Stationary Attention** vs. **Non-Stationary Attention (NS-DoT)**
   - **Channel-Independent (Flat)** vs. **Multi-Dimensional (Non-Flat)** tokenization.
2. **Unified Data Loader**: Supports sliding-window sequence slicing for Direct Multi-Step (`DMS`) or Iterative Multi-Step (`IMS`) forecasting. Automatically handles calendar-based temporal cyclical coordinates (`DOY_frac`, `TOD_frac`), falling back to relative positional encodings if missing.
3. **Model Dependency Injection**: Decoupled train loop supporting any compatible model backbone without duplicate pretraining loops.
4. **Geoscientific Metrics & Flagship Plots**: Zero-redundancy evaluation metrics ($NSE$, $D_{KL}$, $RMSE$, $MAE$, $PBIAS$) calculated and outputted as a unified multi-panel publication-grade panel (Time series overlay + Correlation identity plot + Scaled probability density histogram overlay).
5. **Cross-Platform Compatibility**: Fully OS-agnostic pathing (`pathlib`) and dynamic hardware accelerator selection (`cuda` -> `mps` -> `cpu`).

---

## 📁 Repository Structure

```directory
NS-DoT_v2/
├── configs/                     # Central YAML configuration files
│   ├── data_config.yaml         # Dataset loader and normalisation parameters
│   └── model_config.yaml        # Transformer backbone hyperparameters
├── data/                        # Project datasets directory
│   ├── raw/                     # Original high-frequency raw split files (.data)
│   └── processed/               # Processed/normalized chronological sequence split files (.pt)
├── experiments/                 # Saved experiment outputs (predictions, truths, metrics, and plots)
│   ├── comparison/              # Flagship multi-model comparison runs (RMSE comparisons & CSV metrics)
│   ├── hl_vs_ph/                # Section 4.6 HL vs PH error analysis heatmaps
│   └── uncertainty_analysis/    # Section 4.7 Probabilistic 1-sigma uncertainty analysis outputs
├── notebooks/                   # Jupyter reproducibility panels
│   ├── master_results.ipynb     # Interactive evaluator (Sec 4.1 to Sec 4.7 panels, zero-inference)
│   └── test_framework.ipynb     # Unit testing & smoke testing interface
├── src/                         # Core Python codebase
│   ├── config.py                # Configuration loader and parser
│   ├── plotting.py              # Central publication plotting library (Time Series, scatters, heatmaps, PDFs)
│   ├── utils.py                 # Evaluation metrics library (RMSE, NSE, D_KL, MAE calculation)
│   ├── data/                    # Data pipeline submodule
│   │   ├── dataset.py           # Unified PyTorch TimeSeriesDataset (supports Flat sequences and normalization)
│   │   └── pipeline.py          # Data Ingestion, splits, and temporal fraction encoder
│   ├── models/                  # Neural network model submodule
│   │   ├── backbone.py          # Assembles structural combinations (Flat vs Standard Seq2Seq)
│   │   ├── layers.py            # Bounded attention logits capping & Non-Stationary normalization layer
│   │   └── embeddings.py        # Positional and value sequence embeddings
│   └── training/                # Training submodule
│       ├── losses.py            # Custom loss functions (MSE, Probabilistic Gaussian NLL Loss)
│       └── trainer.py           # Unified PyTorch Trainer with Automatic Mixed Precision (AMP) support
├── tests/                       # Automated unit tests directory
│   └── test_pipeline.py         # Shape validations, normalization tests, and pipeline integrity checks
├── run_experiments.py           # CLI master experiment runner (Gaussian, Lorenz, Comparison, Uncertainty)
├── train.py                     # Entry point for training a single model configuration
├── pretrain.py                  # Pretraining script for zero-inference monthly validation
├── requirements.txt             # Project Python library dependencies
└── README.md                    # This guidance document
```

---

## 🚀 Getting Started

### 1. Installation

Install the required core packages in your environment:
```bash
pip install torch numpy pandas pyyaml matplotlib tensorboard tqdm
```

### 2. Running Unit Verification Tests
Ensure all 8 model structural combinations compile and run forward-passes flawlessly:
```bash
python -m unittest tests/test_pipeline.py
```

### 3. Training and Evaluation

You can train a model on synthetic datasets or raw tabular data files:

#### Train on Synthetic Sine Waves
```bash
python train.py --data synthetic_sine --config_dir configs
```

#### Train on Chaotic Lorenz Attractor Trajectories
```bash
python train.py --data synthetic_lorenz --config_dir configs
```

#### Train on tab-separated disk files
```bash
python train.py --data path/to/your_data.pt --config_dir configs
```

---

## 🧪 Master Experiment Runner (`run_experiments.py`)

For running comprehensive paper baselines or custom tests, use the master experiment coordinator script:
```bash
python run_experiments.py --experiment [CHOICE] --epochs [N]
```

### `--experiment` Choices:
* `gaussian`: Runs the Gaussian Noise baseline (Section 4.1).
* `nonlinear`: Runs the Non-linear Sine Wave experiment.
* `lorenz`: Runs the Lorenz Attractor multi-prediction horizon experiment (1, 5, 10 steps).
* `high_freq_30min`: Runs the High Frequency 30-minute dataset baseline (Section 4.4).
* `comparison`: Executes a comprehensive cross-model comparison for selected baselines.
* `error_analysis`: Performs multi-prediction error analysis.
* `uncertainty_analysis`: Performs probabilistic 1-sigma uncertainty analysis.
* `pretrained_eval`: Evaluates pre-trained checkpoints directly.
* `exploratory`: Runs lagged mutual information and scatter matrix analysis.
* `all`: Sequentially executes all experiments.

---

## ⚙️ Configuration Files

Modifying architectural components does not require changing source code. Adjust configs in `configs/`:

### `configs/model_config.yaml`
```yaml
is_decoder_only: true    # True for Causal temporal masking; False for Seq2Seq
non_stationary: true     # True for NS-DoT attention; False for standard stationary
flat: true               # True for channel-independent flattening
d_model: 256
d_ff: 1024
h: 8                     # Number of attention heads
N: 1                     # Number of transformer layer blocks
dropout: 0.1
device: "auto"           # 'auto' automatically uses cuda (Nvidia) -> mps (Apple) -> cpu
```

---

## 📊 Publication Plot Outputs

After completing a successful training run, your results will be logged inside the newly created `experiments/` run folder. In addition to saving the best model state dictionary (`best_model.pt`) and Tensorboard tracking logs, it outputs:
1. **`plots/loss_curves.pdf`**: Tracks convergence rate.
2. **`plots/prediction_line_scatter_kldiv.pdf`**: Multi-panel visualization:
   - **Column 1**: Observed vs. Predicted line overlays.
   - **Column 2**: Correlation scatter plots with 1:1 identity guides and embedded $NSE$ values.
   - **Column 3**: Scaled Probability Distribution Function (PDF) histograms shading the intersection region and displaying the Kullback-Leibler Divergence ($D_{KL}$).
