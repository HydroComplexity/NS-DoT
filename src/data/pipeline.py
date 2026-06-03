"""
Data Engineering and Pipeline Module.
Implements file extraction, global statistics calculations, and in-memory synthetic generators.
"""

import glob
import os
import zipfile
import sys
import numpy as np
import pandas as pd
import torch
from pathlib import Path

# NumPy 2.0+ deserialization compatibility patch for older NumPy environments
try:
    import numpy.core.multiarray
    sys.modules['numpy._core.multiarray'] = numpy.core.multiarray
except ImportError:
    pass

# ==========================================
# GHG Zip File Handling and Extraction
# ==========================================

def to_zip(file_path: str) -> None:
    """Converts GHG files to standard ZIP files for extraction."""
    path = Path(file_path)
    if path.suffix == '.ghg':
        path.rename(path.with_suffix('.zip'))

def zip_to_data(zip_file: str, save_dir: str) -> int:
    """Extracts .data file from a zip file into save_dir."""
    try:
        with zipfile.ZipFile(zip_file) as zfile:
            # Find the first .data file in the archive
            for item in zfile.namelist():
                if item.endswith('.data'):
                    zfile.extract(item, path=save_dir)
                    return 0
        return 1
    except Exception as e:
        print(f"Could not extract zip data from {zip_file}: {e}")
        return 1

def preprocess_ghg_folder(folder_dir: str, save_dir: str) -> None:
    """Finds all GHG files in a folder, renames to ZIP, and extracts .data files."""
    folder = Path(folder_dir)
    # 1. Convert GHG to ZIP
    for ghg_file in folder.glob("*.ghg"):
        to_zip(str(ghg_file))

    # 2. Extract ZIP data
    for zip_file in folder.glob("*.zip"):
        zip_to_data(str(zip_file), save_dir)


# ==========================================
# File Readers and Statistics Calculations
# ==========================================

def read_data_file(file_path: str, columns: list = None) -> pd.DataFrame:
    """
    Highly robust reader that dynamically auto-detects:
    - PyTorch serialized `.pt` or binary `.data` files (using torch.load)
    - Tabular CSV/TSV text files (using pd.read_csv)
    """
    path = Path(file_path)
    
    # Try to load as a PyTorch serialized file first
    try:
        try:
            file_data = torch.load(path)
        except TypeError:
            file_data = torch.load(path, weights_only=False)
        if isinstance(file_data, dict):
            # Safe check for 'values' and 'headers' dictionary keys
            vals = file_data.get('values', None)
            hdrs = file_data.get('headers', None)
            if vals is not None:
                df = pd.DataFrame(vals, columns=hdrs)
                if columns is not None:
                    # Safely select columns, allowing DOY_frac/TOD_frac overrides
                    all_cols = [c for c in columns if c in df.columns]
                    if "DOY_frac" in df.columns and "DOY_frac" not in all_cols:
                        all_cols = ["DOY_frac", "TOD_frac"] + all_cols
                    return df[all_cols]
                return df
        elif isinstance(file_data, (np.ndarray, torch.Tensor)):
            # Fallback if it is a raw tensor/array
            if isinstance(file_data, torch.Tensor):
                file_data = file_data.cpu().numpy()
            df = pd.DataFrame(file_data)
            if columns is not None and len(columns) <= df.shape[1]:
                df.columns = columns[:df.shape[1]]
            return df
    except Exception:
        # Fallback to tabular text reader
        pass

    # Standard CSV / TSV loading for text-based raw files
    try:
        df = pd.read_csv(path, skiprows=7, sep='\t', engine='python')
    except Exception:
        try:
            df = pd.read_csv(path, sep=None, engine='python')
        except Exception as e:
            raise ValueError(f"Failed to parse file {path.resolve()}: {e}")
            
    if columns is not None:
        exist_cols = [c for c in columns if c in df.columns]
        if len(exist_cols) > 0:
            return df[exist_cols]
    return df


def compute_global_stats(file_paths: list, columns: list) -> dict:
    """
    Computes global mean, standard deviation, minimum, and maximum strictly over the training file list
    to prevent scientific data leakage.
    Returns:
        dict: A dictionary containing torch.Tensors for 'mean', 'std', 'min', and 'max'.
    """
    means = []
    lens = []
    mins = []
    maxs = []
    
    # 1. Compute weighted mean, global min, global max
    for path in file_paths:
        df = read_data_file(path, columns)
        # Exclude absolute temporal coordinates from scaling stats
        features_only = df[[c for c in columns if c not in ["DOY_frac", "TOD_frac"]]]
        lens.append(len(features_only))
        means.append(features_only.mean(axis=0).values)
        mins.append(features_only.min(axis=0).values)
        maxs.append(features_only.max(axis=0).values)
        
    lens = np.array(lens)
    means = np.array(means)
    global_mean = np.average(means, axis=0, weights=lens)
    
    # Global min and max are simply the element-wise min and max across all files
    global_min = np.minimum.reduce(mins)
    global_max = np.maximum.reduce(maxs)
    global_max_abs = np.maximum(np.abs(global_min), np.abs(global_max))

    # 2. Compute weighted standard deviation
    vars_sum = []
    for path in file_paths:
        df = read_data_file(path, columns)
        features_only = df[[c for c in columns if c not in ["DOY_frac", "TOD_frac"]]]
        var = (features_only.values - global_mean) ** 2
        vars_sum.append(np.mean(var, axis=0))
        
    vars_sum = np.array(vars_sum)
    global_var = np.average(vars_sum, axis=0, weights=lens)
    global_std = np.sqrt(global_var)

    return {
        'mean': torch.tensor(global_mean, dtype=torch.float32),
        'std': torch.tensor(global_std, dtype=torch.float32),
        'min': torch.tensor(global_min, dtype=torch.float32),
        'max': torch.tensor(global_max, dtype=torch.float32),
        'max_abs': torch.tensor(global_max_abs, dtype=torch.float32)
    }


# ==========================================
# In-Memory Synthetic Dataset Generators
# ==========================================

def generate_gaussian_noise(num_points: int = 10000) -> pd.DataFrame:
    """
    Generates independent Gaussian time series (X, Y, Z) with linear and non-linear mean non-stationarities.
    Matches Equation (6) exactly for t in [0, 5]:
      X(t) = eps_x_t
      Y(t) = 2 * t + eps_y_t
      Z(t) = t^2 + eps_z_t
      
    where eps ~ N(0, 1) represents independent standard Gaussian white noise sequences.
    """
    np.random.seed(42)
    
    eps_x = np.random.normal(0, 1, num_points)
    eps_y = np.random.normal(0, 1, num_points)
    eps_z = np.random.normal(0, 1, num_points)
    
    # Time variable t ranging from 0 to 5
    t = np.linspace(0, 5, num_points)
    
    X = eps_x
    Y = 2 * t + eps_y
    Z = (t ** 2) + eps_z
    
    return pd.DataFrame({'X': X, 'Y': Y, 'Z': Z})


def generate_synthetic_sine(num_points: int = 10000, alpha: float = 0.1, beta: float = 0.05) -> pd.DataFrame:
    """
    Generates 4D synthetic Sine waves with time-varying amplitude, frequency, and noise.
    Matches Equation (7) exactly for t in [0, 20]:
      W(t) = sin(t) + alpha * eps_w
      X(t) = beta * t * sin(t) + alpha * eps_x
      Y(t) = sin(beta * t^2) + alpha * eps_y
      Z(t) = sin(t) + beta * t * alpha * eps_z
    where alpha = 0.1, beta = 0.05, and eps ~ N(0, 1) are standard Gaussian noises.
    """
    np.random.seed(42)
    T = np.linspace(0, 20, num_points, dtype=np.float32)
    
    eps_w = np.random.normal(0, 1, num_points)
    eps_x = np.random.normal(0, 1, num_points)
    eps_y = np.random.normal(0, 1, num_points)
    eps_z = np.random.normal(0, 1, num_points)
    
    W = np.sin(T) + alpha * eps_w
    X = beta * T * np.sin(T) + alpha * eps_x
    Y = np.sin(beta * (T * T)) + alpha * eps_y
    Z = np.sin(T) + beta * T * alpha * eps_z

    return pd.DataFrame({'W': W, 'X': X, 'Y': Y, 'Z': Z})


def generate_lorenz_attractor(steps: int = 10000, dt: float = 0.01) -> pd.DataFrame:
    """
    Generates standard chaotic trajectories using 3-dimensional Lorenz Attractor equations.
    """
    sigma, beta, rho = 10.0, 8.0/3.0, 28.0
    x, y, z = 1.0, 1.0, 1.0
    trajectory = []

    for _ in range(steps):
        dx = sigma * (y - x) * dt
        dy = (x * (rho - z) - y) * dt
        dz = (x * y - beta * z) * dt
        x += dx
        y += dy
        z += dz
        trajectory.append((x, y, z))

    return pd.DataFrame(trajectory, columns=['X', 'Y', 'Z'])
