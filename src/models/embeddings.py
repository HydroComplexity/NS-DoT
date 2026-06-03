"""
Spatio-Temporal and Relative Positional Embeddings Module.
Implements cyclic Day-of-Year (DOY) / Time-of-Day (TOD) encodings and relative positional encodings.
"""

import math
import numpy as np
import torch
import torch.nn as nn

class RelativePositionalEncoding(nn.Module):
    """
    Implements a reverse-sequence relative positional encoding giving the
    highest weight to the most recent input (the last timestamp in the window).
    Uses standard sinusoidal projections based on reverse-sequence indices.
    If flat is active:
    - Repeats the positional encoding across all features within the same time step.
    - Applies a learned feature spatial embedding to distinguish channels.
    """
    def __init__(self, d_model: int, dropout: float = 0.1, feature_length: int = 7, flat: bool = True):
        super(RelativePositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.d_model = d_model
        self.feature_length = feature_length
        self.flat = flat
        
        if self.flat:
            # Learnable spatial (feature-channel) embedding for flat sequence tokenization
            self.feature_idx = torch.arange(0, feature_length)
            self.spatial_emb = nn.Embedding(feature_length, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape [Batch, SeqLen, d_model]
        """
        batch_size = x.size(0)
        seq_len = x.size(1)
        device = x.device
        
        # 1. Compute dynamic sinusoidal positional encodings on the fly
        if self.flat:
            num_time_steps = seq_len // self.feature_length
            # All features at the same time step receive the exact same position index
            position = torch.arange(num_time_steps - 1, -1, -1, device=device).unsqueeze(1).float()
            position = torch.repeat_interleave(position, self.feature_length, dim=0)
        else:
            position = torch.arange(seq_len - 1, -1, -1, device=device).unsqueeze(1).float()
            
        div_term = torch.exp(torch.arange(0, self.d_model, 2, device=device).float() * -(math.log(10000.0) / self.d_model))
        
        pe = torch.zeros(seq_len, self.d_model, device=device)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # Shape [1, seq_len, self.d_model]

        # 2. Add spatial embeddings if inputs are flat
        if self.flat:
            num_time_steps = seq_len // self.feature_length
            feat_indices = self.feature_idx.repeat(num_time_steps).to(device)
            feat_emb = self.spatial_emb(feat_indices).unsqueeze(0)  # Shape [1, seq_len, d_model]
            x = x + feat_emb

        x = x + pe
        return self.dropout(x)


class SpatioTemporalCyclicEmbedding(nn.Module):
    """
    Implements cyclic spatio-temporal coordinates:
    - Calendar absolute cyclical coordinates: Day of Year (DOY) and Time of Day (TOD)
      mapped via standard trigonometric sine/cosine projections.
    - Spatial coordinates: Channel-wise embeddings via nn.Embedding mapping
      individual variable channels (e.g. CO2, Temperature) to the model dimension.
    """
    def __init__(self, d_model: int, dropout: float = 0.1, feature_length: int = 7, flat: bool = True):
        super(SpatioTemporalCyclicEmbedding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.d_model = d_model
        self.feature_length = feature_length
        self.flat = flat
        
        if self.flat:
            # Learnable spatial (feature-channel) embedding for flat sequence tokenization
            self.feature_idx = torch.arange(0, feature_length)
            self.spatial_emb = nn.Embedding(feature_length, d_model)

    def forward(self, x: torch.Tensor, enc_frac: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape [Batch, SeqLen * feature_length, d_model] (flat)
               or [Batch, SeqLen, d_model] (non-flat)
            enc_frac: Fractional absolute temporal coordinates of shape [Batch, SeqLen, 2]
                      where column 0 is DOY fraction and column 1 is TOD fraction.
        """
        batch_size = x.size(0)
        seq_len = x.size(1)
        device = x.device

        # 1. Cyclical DOY and TOD encodings
        div_term = torch.exp(torch.arange(0, self.d_model, 2).float() * -(math.log(10000.0) / self.d_model)).to(device)
        
        # Extract fractional coordinates and scale to radians [0, 2pi]
        doy_rad = enc_frac[:, :, 0].unsqueeze(-1) * 2.0 * np.pi  # [B, NumTimeSteps, 1]
        tod_rad = enc_frac[:, :, 1].unsqueeze(-1) * 2.0 * np.pi  # [B, NumTimeSteps, 1]

        if self.flat:
            # Under flat tokenization, repeat each time-step coordinate across all features
            doy_rad = doy_rad.repeat_interleave(self.feature_length, dim=1)
            tod_rad = tod_rad.repeat_interleave(self.feature_length, dim=1)

        doy_pe = torch.zeros_like(x).to(device)
        tod_pe = torch.zeros_like(x).to(device)

        doy_pe[:, :, 0::2] = torch.sin(doy_rad * div_term)
        doy_pe[:, :, 1::2] = torch.cos(doy_rad * div_term)

        tod_pe[:, :, 0::2] = torch.sin(tod_rad * div_term)
        tod_pe[:, :, 1::2] = torch.cos(tod_rad * div_term)

        # 2. Combine: input + spatial embeddings (only if flat) + cyclical temporal embeddings
        if self.flat:
            num_time_steps = seq_len // self.feature_length
            feat_indices = self.feature_idx.repeat(num_time_steps).to(device)
            feat_emb = self.spatial_emb(feat_indices).unsqueeze(0)  # Shape [1, seq_len, d_model]
            out = x + feat_emb + doy_pe + tod_pe
        else:
            out = x + doy_pe + tod_pe
            
        return self.dropout(out)
