"""
Neural Network Layers Module.
Implements pre-processors, post-processors, projectors, layer norms, FFN, 
and Multi-Headed Attention incorporating Delta and Tau non-stationary gating.
"""

import math
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from src.data.dataset import normalize_data, denormalize_data

def clones(module, N):
    """Produce N identical layers."""
    return nn.ModuleList([copy.deepcopy(module) for _ in range(N)])


class LayerNorm(nn.Module):
    """Construct a standard PyTorch LayerNorm module."""
    def __init__(self, features, eps=1e-8):
        super(LayerNorm, self).__init__()
        self.a_2 = nn.Parameter(torch.ones(features))
        self.b_2 = nn.Parameter(torch.zeros(features))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(-1, keepdim=True)
        std = x.std(-1, keepdim=True)
        return self.a_2 * (x - mean) / (std + self.eps) + self.b_2


class SublayerConnection(nn.Module):
    """
    A residual connection followed by a layer norm.
    Uses pre-norm configuration (norm is applied first as opposed to last).
    """
    def __init__(self, size, dropout):
        super(SublayerConnection, self).__init__()
        self.norm = LayerNorm(size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, sublayer):
        """Apply residual connection to any sublayer with the same size."""
        return x + self.dropout(sublayer(self.norm(x)))


class PositionwiseFeedForward(nn.Module):
    """Implements FFN equations with dropout."""
    def __init__(self, d_model, d_ff, dropout=0.1):
        super(PositionwiseFeedForward, self).__init__()
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.w_2(self.dropout(F.relu(self.w_1(x))))


class PreProcess(nn.Module):
    """Unified Pre-processor projecting raw values to d_model space, supporting flat and non-flat modes."""
    def __init__(self, d_model, feature_length=7, flat=True):
        super(PreProcess, self).__init__()
        self.d_model = d_model
        self.feature_length = feature_length
        self.flat = flat
        
        if self.flat:
            # Separate projection layer for each feature channel
            self.linears = nn.ModuleList([nn.Linear(1, d_model) for _ in range(self.feature_length)])
        else:
            self.linear = nn.Linear(feature_length, d_model)

    def forward(self, x):
        # x shape: [Batch, SeqLen, FeatureLength]
        if self.flat:

            out = self.linears[0](x.flatten(1,2).unsqueeze(-1))
            
            # different projections for each feature
            projected = []
            # for i in range(self.feature_length):
            #     feat = x[:, :, i:i+1]  # [Batch, SeqLen, 1]
            #     projected.append(self.linears[i](feat))  # [Batch, SeqLen, d_model]
            # stacked = torch.stack(projected, dim=2)  # [Batch, SeqLen, FeatureLength, d_model]
            # return stacked.reshape(x.shape[0], -1, self.d_model)  # [Batch, SeqLen * FeatureLength, d_model]
        else:
            return self.linear(x)


class NonStationaryPreProcess(nn.Module):
    """
    Unified NonStationary Pre-processor supporting flat and non-flat modes:
    - Calculates window-level statistics cleanly on the 3D tensor [Batch, SeqLen, FeatureLength]
    - Normalizes the input sequence dynamically based on normalization_method
    - Projects the normalized values to d_model space
    """
    def __init__(self, d_model, feature_length=7, flat=True, normalization_method="mean"):
        super(NonStationaryPreProcess, self).__init__()
        self.d_model = d_model
        self.feature_length = feature_length
        self.flat = flat
        self.normalization_method = normalization_method
        
        if self.flat:
            self.linears = nn.ModuleList([nn.Linear(1, d_model) for _ in range(self.feature_length)])
        else:
            self.linear = nn.Linear(feature_length, d_model)

    def forward(self, x):
        eps = 1e-8
        # x shape: [Batch, SeqLen, FeatureLength]
        
        normalized_x, stats = normalize_data(x, method=self.normalization_method, axis=1, eps=eps)
        
        if self.flat:

            out = self.linears[0](normalized_x.flatten(1,2).unsqueeze(-1))

            # different projections for each feature
            # projected = []
            # for i in range(self.feature_length):
            #     feat = normalized_x[:, :, i:i+1]  # [Batch, SeqLen, 1]
            #     projected.append(self.linears[i](feat))
            # stacked = torch.stack(projected, dim=2)
            # out = stacked.reshape(x.shape[0], -1, self.d_model)
        else:
            out = self.linear(normalized_x)
            
        return [out, stats]


class PostProcess(nn.Module):
    """Unified Post-processor mapping d_model space to output dimensions, supporting flat and non-flat modes."""
    def __init__(self, d_model, feature_length=7, flat=True):
        super(PostProcess, self).__init__()
        self.d_model = d_model
        self.feature_length = feature_length
        self.flat = flat
        
        if self.flat:
            self.linear = nn.Linear(d_model, 2)
        else:
            self.linear = nn.Linear(d_model, feature_length * 2)

    def forward(self, x):
        out = self.linear(x)
        if self.flat:
            # out shape: [Batch, SeqLen * FeatureLength, 2]
            out_log_sigma = out[:, :, 1].unsqueeze(-1)
            out_mean = out[:, :, 0].unsqueeze(-1)
            
            # Reshape flat outputs back to original 3D shape [Batch, SeqLen, FeatureLength]
            seq_len = out_mean.shape[1] // self.feature_length
            out_mean = out_mean.reshape(out_mean.shape[0], seq_len, self.feature_length)
            out_log_sigma = out_log_sigma.reshape(out_log_sigma.shape[0], seq_len, self.feature_length)
        else:
            # out shape: [Batch, SeqLen, feature_length * 2]
            out_log_sigma = out[:, :, self.feature_length:]
            out_mean = out[:, :, :self.feature_length]
        
        # Antilog to get normalized variance directly
        var = torch.exp(2.0 * out_log_sigma)
        return [out_mean, var]


class NonStationaryPostProcess(nn.Module):
    """
    Unified Post-processor for Non-Stationary time series supporting flat and non-flat modes:
    - Generates predicted mean and log-sigma distributions (for Gaussian NLL)
    - Dynamically restores the temporal mean and std to unnormalize the outputs
    """
    def __init__(self, d_model, feature_length=7, flat=True, normalization_method="mean"):
        super(NonStationaryPostProcess, self).__init__()
        self.d_model = d_model
        self.feature_length = feature_length
        self.flat = flat
        self.normalization_method = normalization_method

        self.linear1 = nn.Linear(self.d_model, self.d_model * 2)
        self.linear2 = nn.Linear(self.d_model * 2, self.d_model)
        if self.flat:
            self.linear3 = nn.Linear(self.d_model, 2)
        else:
            self.linear3 = nn.Linear(self.d_model, feature_length * 2)
        self.relu = nn.ReLU()

    def forward(self, x, stats):
        # x is [Batch, SeqLen, d_model]
        # stats is [2, Batch, 1, FeatureLength]
        out = self.linear3(self.relu(self.linear2(self.relu(self.linear1(x)))))
        
        stat1 = stats[0]  # mean / min_val / max_abs
        stat2 = stats[1]  # std / max_val / dummy_zeros
        eps = 1e-8

        # Determine the scaling factor dynamically
        if self.normalization_method == "max-min":
            scale = stat2 - stat1
        elif self.normalization_method == "max-abs":
            scale = stat1
        else:  # Z-score "mean"
            scale = stat2
        
        if self.flat:
            # out has shape [Batch, SeqLen * FeatureLength, 2]
            out_log_sigma = out[:, :, 1].unsqueeze(-1)  # [Batch, SeqLen * FeatureLength, 1]
            out = out[:, :, 0].unsqueeze(-1)            # [Batch, SeqLen * FeatureLength, 1]
            
            # Repeat stats to match flat structure [Batch, SeqLen * FeatureLength, 1]
            seq_len = x.shape[1] // self.feature_length
            flat_stat1 = stat1.repeat(1, seq_len, 1).reshape(x.shape[0], -1, 1)
            flat_stat2 = stat2.repeat(1, seq_len, 1).reshape(x.shape[0], -1, 1)
            flat_scale = scale.repeat(1, seq_len, 1).reshape(x.shape[0], -1, 1)
            
            out_unnormalized = denormalize_data(out, method=self.normalization_method, stats=(flat_stat1, flat_stat2))
            out_log_sigma_unnormalized = out_log_sigma + torch.log(flat_scale + eps)
            var_unnormalized = torch.exp(2.0 * out_log_sigma_unnormalized)
            
            # Reshape flat outputs back to original 3D shape [Batch, SeqLen, FeatureLength]
            out_unnormalized = out_unnormalized.reshape(out_unnormalized.shape[0], seq_len, self.feature_length)
            var_unnormalized = var_unnormalized.reshape(var_unnormalized.shape[0], seq_len, self.feature_length)
        else:
            # out has shape [Batch, SeqLen, feature_length * 2]
            out_log_sigma = out[:, :, self.feature_length:]
            out_mean = out[:, :, :self.feature_length]
            
            out_unnormalized = denormalize_data(out_mean, method=self.normalization_method, stats=(stat1, stat2))
            out_log_sigma_unnormalized = out_log_sigma + torch.log(scale + eps)
            var_unnormalized = torch.exp(2.0 * out_log_sigma_unnormalized)
            
        return [out_unnormalized, var_unnormalized]


class Projector(nn.Module):
    """
    Custom Projector module used inside NS-DoT attention:
    Maps the input series and its temporal statistics to dynamic scaling and shifting factors.
    """
    def __init__(self, history_length, feature_length, d_model, d_ff, d_out, flat=True):
        super(Projector, self).__init__()
        self.history_length = history_length
        self.feature_length = feature_length
        self.d_model = d_model
        self.d_ff = d_ff
        self.d_out = d_out
        self.flat = flat

        # Stable 2-layer FFN combining the flattened inputs and statistics
        input_dim = (self.feature_length * self.history_length) + self.feature_length
        self.linear1 = nn.Linear(input_dim, self.d_model)
        self.linear2 = nn.Linear(self.d_model, self.d_ff)
        self.linear3 = nn.Linear(self.d_ff, self.d_model//2)
        self.linear4 = nn.Linear(self.d_model//2, self.d_out)

        self.relu = nn.ReLU()

        # Initialize output layers to zero weights to start training as a standard stationary model
        nn.init.constant_(self.linear4.weight, 0)
        nn.init.constant_(self.linear4.bias, 0)

    def forward(self, x_tuple):
        """
        x_tuple contains:
          - x: Flattened normalized inputs [Batch, history_length * feature_length, 1]
          - stats: Precomputed mean/std [2, Batch, feature_length, 1]
        """
        x, stats = x_tuple[0], x_tuple[1]
        
        # Flatten tensors for feed-forward layers without redundant slicing
        temp_x = torch.flatten(x, start_dim=1)
        temp_stats = torch.flatten(stats, start_dim=1)
        
        inputs = torch.cat((temp_x, temp_stats), dim=1)
        
        out = self.relu(self.linear1(inputs))
        out = self.relu(self.linear2(out))
        out = self.relu(self.linear3(out))
        out = self.linear4(out)
        
        # Reshape to expected attention scaling factor sizes
        if self.flat:
            out = out.reshape(-1, self.feature_length, self.d_out // self.feature_length)
        return out

import matplotlib.pyplot as plt
def attention(query, key, value, mask=None, delta=None, tau=None, dropout=0.0, delta_gate=None, tau_gate=None, flat=True):
    """
    Implements standard Scaled Dot Product Attention with optional
    Non-Stationary shifts (delta) and scaling (tau) coefficients.
    """
    d_k = query.size(-1)
    matmul_out = torch.matmul(query, key.transpose(-2, -1))

    # Apply Non-Stationary adjustments (if delta and tau are provided)
    if delta is not None and tau is not None:
        if not flat:
            # tau has shape [Batch, 1], delta has shape [Batch, history_length] (which is matmul_out.shape[-1])
            # Squeeze/unsqueeze to match attention maps [Batch, heads, SeqLen, SeqLen] and broadcast
            tau = tau.unsqueeze(1).unsqueeze(1)    # [Batch, 1, 1, 1]
            delta = delta.unsqueeze(1).unsqueeze(1)  # [Batch, 1, 1, SeqLen]
        else:
            feature_length = tau.shape[-1]
            input_length = matmul_out.shape[-1] // feature_length

            # Re-tile scaling matrices to cover sequence lengths
            tau = torch.tile(tau, (1, input_length, input_length)).unsqueeze(1)
            delta = torch.tile(delta, (1, input_length, 1))
            delta = delta[:, :matmul_out.shape[-1]].unsqueeze(1)

        # Apply de-stationary gates
        matmul_out = (matmul_out * tau_gate * tau) + (delta_gate * delta)

    scores = matmul_out / math.sqrt(d_k)


    # Apply soft bounding to prevent attention logit explosion and softmax saturation (NaN/Inf)
    scores = 10.0 * torch.tanh(scores / 10.0)

    if mask is not None:
        scores = scores.masked_fill(mask == 0, float('-inf'))

    p_attn = F.softmax(scores, dim=-1)
    p_attn = F.dropout(p_attn, p=dropout)
    return torch.matmul(p_attn, value), p_attn


class MultiHeadedAttention(nn.Module):
    """Consolidated Multi-Headed Attention incorporating de-stationary projection gates."""
    def __init__(self, h, d_model, dropout=0.1, flat=True):
        super(MultiHeadedAttention, self).__init__()
        assert d_model % h == 0
        self.d_k = d_model // h
        self.h = h
        self.p = dropout
        self.linears = clones(nn.Linear(d_model, d_model), 4)
        self.attn = None
        self.flat = flat

    def forward(self, query, key, value, mask=None, delta=None, tau=None, delta_gate=None, tau_gate=None):
        if mask is not None:
            mask = mask.unsqueeze(1)  # Share mask across all h heads
            
        nbatches = query.size(0)
        
        # Project inputs to h heads in batch
        query, key, value = [l(x).view(nbatches, -1, self.h, self.d_k).transpose(1, 2) 
                             for l, x in zip(self.linears, (query, key, value))]
        
        # Calculate dot product attention
        x, self.attn = attention(query, key, value, mask=mask, delta=delta, tau=tau, 
                                 dropout=self.p, delta_gate=delta_gate, tau_gate=tau_gate,
                                 flat=self.flat)
        
        # Concatenate heads and project output
        x = x.transpose(1, 2).contiguous().view(nbatches, -1, self.h * self.d_k)
        
        return self.linears[-1](x)
