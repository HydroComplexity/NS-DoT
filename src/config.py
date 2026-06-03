"""
Core Configuration Module.
Defines strong-typed dataclasses for project hyperparameters and loads YAML configs.
"""

import os
from dataclasses import dataclass, field
from typing import List, Union
import yaml
from pathlib import Path

@dataclass
class DataConfig:
    history_length: int = 10
    prediction_horizon: int = 10
    column_names: List[str] = field(default_factory=list)
    normalization: str = "max-min"
    stride: int = 5
    batch_size: int = 4096
    epochs: int = 10
    learning_rate: float = 0.0001
    weight_decay: float = 0.0001
    early_stopping_patience: int = 10

@dataclass
class ModelConfig:
    is_decoder_only: bool = True
    non_stationary: bool = True
    flat: bool = True
    d_model: int = 256
    d_ff: int = 1024
    h: int = 8
    N: int = 1
    dropout: float = 0.1
    device: str = "auto"
    use_amp: bool = False
    loss_type: str = "mse"

@dataclass
class AppConfig:
    data: DataConfig
    model: ModelConfig

def load_config(config_dir: Union[str, Path] = "configs") -> AppConfig:
    """
    Loads data_config.yaml and model_config.yaml from the specified directory
    and maps them to dataclass objects.
    """
    config_path = Path(config_dir)
    data_yaml_path = config_path / "data_config.yaml"
    model_yaml_path = config_path / "model_config.yaml"

    # Load Data Config
    if not data_yaml_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {data_yaml_path}")
    with open(data_yaml_path, "r") as f:
        data_dict = yaml.safe_load(f)
    data_config = DataConfig(**data_dict)

    # Load Model Config
    if not model_yaml_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {model_yaml_path}")
    with open(model_yaml_path, "r") as f:
        model_dict = yaml.safe_load(f)
    model_config = ModelConfig(**model_dict)

    return AppConfig(data=data_config, model=model_config)
