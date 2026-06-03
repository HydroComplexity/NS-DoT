"""
Model Backbone and Assembly Factory Module.
Implements the core Transformer architectures, including standard stationary
and non-stationary (NS-DoT) variants, and a unified `make_model` compiler.
"""

import copy
import torch
import torch.nn as nn
from .layers import (
    clones, LayerNorm, SublayerConnection, PositionwiseFeedForward,
    MultiHeadedAttention, PreProcess, PostProcess, Projector,
    NonStationaryPreProcess, NonStationaryPostProcess
)
from .embeddings import RelativePositionalEncoding, SpatioTemporalCyclicEmbedding

def generate_causal_mask(seq_len, flat, feature_length, device):
    """
    Generates a mathematically complete causal mask
    - Standard upper-triangular mask for non-flat sequences.
    - Repeated block-diagonal step-wise causal mask for flat sequences
      allowing features within the same step to attend bidirectionally.
    """
    if flat:
        num_steps = seq_len // feature_length
        step_mask = torch.triu(torch.ones(num_steps, num_steps, device=device), diagonal=1) == 0
        # Expand block-wise to allow bidirectional feature dependencies within the same timestamp
        tgt_mask = torch.repeat_interleave(step_mask, feature_length, dim=0)
        tgt_mask = torch.repeat_interleave(tgt_mask, feature_length, dim=1)
    else:
        tgt_mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1) == 0
    return tgt_mask.unsqueeze(0)

# =====================================================================
# ### Decoder Only Transformer ###
# =====================================================================

class DecoderOnlyTransformer(nn.Module):
    """
    Standard Stationary Decoder-Only Transformer architecture.
    Useful as a baseline for autoregressive time series forecasting.
    """
    def __init__(self, decoder, preprocess, postprocess, embedding):
        super(DecoderOnlyTransformer, self).__init__()
        self.decoder = decoder
        self.preprocess = preprocess
        self.postprocess = postprocess
        self.embedding = embedding

    def forward(self, src, src_enc_frac=None, mask=None):
        # Embed raw features
        x = self.preprocess(src)
        if src_enc_frac is not None and isinstance(self.embedding, SpatioTemporalCyclicEmbedding):
            x = self.embedding(x, src_enc_frac)
        else:
            x = self.embedding(x)
            
        if mask is None:
            flat = getattr(self.preprocess, "flat", False)
            feature_length = getattr(self.preprocess, "feature_length", 1)
            mask = generate_causal_mask(x.size(1), flat, feature_length, x.device)

        dec_out = self.decoder(x, mask)
        return self.postprocess(dec_out)


class NSDecoderOnlyTransformer(nn.Module):
    """
    Non-Stationary Decoder-Only Transformer (NS-DoT) architecture:
    - Pre-process scales inputs and extracts local statistics.
    - Projectors compute temporal attention shift (delta) and scaling (tau) keys.
    - Post-process restores temporal scale to outputs dynamically.
    """
    def __init__(self, decoder, preprocess, postprocess, embedding, proj_delta, proj_tau):
        super(NSDecoderOnlyTransformer, self).__init__()
        self.decoder = decoder
        self.preprocess = preprocess
        self.postprocess = postprocess
        self.embedding = embedding
        self.proj_delta = proj_delta
        self.proj_tau = proj_tau

    def forward(self, src, src_enc_frac=None, mask=None):
        # 1. Non-Stationary pre-processing & temporal stat calculation
        x, stats = self.preprocess(src)
        
        # 2. Add spatio-temporal cyclical embeddings
        if src_enc_frac is not None and isinstance(self.embedding, SpatioTemporalCyclicEmbedding):
            x = self.embedding(x, src_enc_frac)
        else:
            x = self.embedding(x)

        if mask is None:
            flat = getattr(self.preprocess, "flat", False)
            feature_length = getattr(self.preprocess, "feature_length", 1)
            mask = generate_causal_mask(x.size(1), flat, feature_length, x.device)

        # 3. Dynamic Attention scaling keys
        delta = self.proj_delta([src, stats[0]])
        log_tau = self.proj_tau([src, stats[1]])
        log_tau = 5.0 * torch.tanh(log_tau / 5.0)  # Bound mapping to prevent NaNs
        tau = torch.exp(log_tau)

        # 4. Forward decoder layers using NS keys
        dec_out = self.decoder(x, mask, delta=delta, tau=tau)
        
        # 5. Restore temporal statistics
        out, var = self.postprocess(dec_out, stats)
        return [out, var]


class DecoderNS(nn.Module):
    """Stack of N non-stationary decoder layers."""
    def __init__(self, layer, N):
        super(DecoderNS, self).__init__()
        self.layers = clones(layer, N)
        self.norm = LayerNorm(layer.size)

    def forward(self, x, mask, delta=None, tau=None):
        for layer in self.layers:
            x = layer(x, mask, delta=delta, tau=tau)
        return self.norm(x)


class DecoderLayerNS(nn.Module):
    """Single Non-Stationary Decoder Layer with dynamic scaling gates."""
    def __init__(self, size, self_attn, feed_forward, dropout):
        super(DecoderLayerNS, self).__init__()
        self.size = size
        self.self_attn = self_attn
        self.feed_forward = feed_forward
        self.sublayer = clones(SublayerConnection(size, dropout), 2)
        
        # Learnable gating multipliers initializing at 0.01 (as in standard papers)
        self.delta_gate = nn.Parameter(torch.full((1,), 0.01))
        self.tau_gate = nn.Parameter(torch.full((1,), 0.01))

    def forward(self, x, mask, delta=None, tau=None):
        x = self.sublayer[0](x, lambda x: self.self_attn(x, x, x, mask, delta, tau, self.delta_gate, self.tau_gate))
        return self.sublayer[1](x, self.feed_forward)


class Decoder(nn.Module):
    """Stack of N standard stationary decoder layers."""
    def __init__(self, layer, N):
        super(Decoder, self).__init__()
        self.layers = clones(layer, N)
        self.norm = LayerNorm(layer.size)

    def forward(self, x, mask):
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x)


class DecoderLayer(nn.Module):
    """Single standard stationary Decoder Layer."""
    def __init__(self, size, self_attn, feed_forward, dropout):
        super(DecoderLayer, self).__init__()
        self.size = size
        self.self_attn = self_attn
        self.feed_forward = feed_forward
        self.sublayer = clones(SublayerConnection(size, dropout), 2)

    def forward(self, x, mask):
        x = self.sublayer[0](x, lambda x: self.self_attn(x, x, x, mask))
        return self.sublayer[1](x, self.feed_forward)


# =====================================================================
# ### Encoder Decoder Transformer ###
# =====================================================================

class EncoderDecoderTransformer(nn.Module):
    """
    Standard Encoder-Decoder Transformer architecture.
    Slices history for encoder, and autoregressively generates horizon forecast.
    """
    def __init__(self, encoder, decoder, preprocess_e, preprocess_d, postprocess, embedding_src, embedding_tgt, flat=True, feature_length=7):
        super(EncoderDecoderTransformer, self).__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.preprocess_e = preprocess_e
        self.preprocess_d = preprocess_d
        self.postprocess = postprocess
        self.embedding_src = embedding_src
        self.embedding_tgt = embedding_tgt
        self.flat = flat
        self.feature_length = feature_length

    def forward(self, src, tgt, src_enc_frac=None, tgt_enc_frac=None, src_mask=None, tgt_mask=None):
        # Encode
        x_src = self.preprocess_e(src)
        if src_enc_frac is not None and isinstance(self.embedding_src, SpatioTemporalCyclicEmbedding):
            x_src = self.embedding_src(x_src, src_enc_frac)
        else:
            x_src = self.embedding_src(x_src)
        memory = self.encoder(x_src, src_mask)

        # Decode
        x_tgt = self.preprocess_d(tgt)
        if tgt_enc_frac is not None and isinstance(self.embedding_tgt, SpatioTemporalCyclicEmbedding):
            x_tgt = self.embedding_tgt(x_tgt, tgt_enc_frac)
        else:
            x_tgt = self.embedding_tgt(x_tgt)

        if tgt_mask is None:
            tgt_mask = generate_causal_mask(x_tgt.size(1), self.flat, self.feature_length, x_tgt.device)

        dec_out = self.decoder(x_tgt, memory, src_mask, tgt_mask)
        return self.postprocess(dec_out)

    def predict(self, src, src_enc_frac=None, prediction_horizon=10):
        self.eval()
        batch_size = src.size(0)
        device = src.device

        # 1. Encode context window
        x_src = self.preprocess_e(src)
        if src_enc_frac is not None and isinstance(self.embedding_src, SpatioTemporalCyclicEmbedding):
            x_src = self.embedding_src(x_src, src_enc_frac)
        else:
            x_src = self.embedding_src(x_src)
        memory = self.encoder(x_src)

        # 2. Initialize decoder with last observed step
        decoder_input = src[:, -1:, :]
        
        # Extrapolate coordinates if SpatioTemporalCyclicEmbedding is active
        use_cyclic = src_enc_frac is not None and isinstance(self.embedding_tgt, SpatioTemporalCyclicEmbedding)
        if use_cyclic:
            dec_enc_frac = src_enc_frac[:, -1:, :]
            if src_enc_frac.size(1) >= 2:
                time_delta = src_enc_frac[:, -1:, :] - src_enc_frac[:, -2:-1, :]
            else:
                time_delta = torch.zeros_like(src_enc_frac[:, -1:, :])
        else:
            dec_enc_frac = None

        predictions = []
        with torch.no_grad():
            for t in range(prediction_horizon):
                x_tgt = self.preprocess_d(decoder_input)
                if use_cyclic:
                    x_tgt = self.embedding_tgt(x_tgt, dec_enc_frac)
                else:
                    x_tgt = self.embedding_tgt(x_tgt)

                tgt_len = decoder_input.size(1)
                if self.flat:
                    tgt_len = tgt_len * self.feature_length
                tgt_mask = generate_causal_mask(tgt_len, self.flat, self.feature_length, device)

                dec_out = self.decoder(x_tgt, memory, tgt_mask=tgt_mask)
                out = self.postprocess(dec_out)

                if isinstance(out, (list, tuple)):
                    out_mean = out[0]
                else:
                    out_mean = out

                next_pred = out_mean[:, -1:, :]

                predictions.append(next_pred)
                decoder_input = torch.cat([decoder_input, next_pred], dim=1)
                
                if use_cyclic:
                    next_frac = (dec_enc_frac[:, -1:, :] + time_delta) % 1.0
                    dec_enc_frac = torch.cat([dec_enc_frac, next_frac], dim=1)

        predictions = torch.cat(predictions, dim=1)
        return predictions


class NSEncoderDecoderTransformer(nn.Module):
    """
    Non-Stationary Encoder-Decoder Transformer (NS-DoT Seq2Seq) architecture:
    - Pre-process scales inputs and extracts local statistics.
    - Projectors compute temporal attention shift (delta) and scaling (tau) keys.
    - Post-process restores temporal scale to outputs dynamically.
    """
    def __init__(self, encoder, decoder, preprocess_e, preprocess_d, postprocess, embedding_src, embedding_tgt, proj_delta, proj_tau, flat=True, feature_length=7):
        super(NSEncoderDecoderTransformer, self).__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.preprocess_e = preprocess_e
        self.preprocess_d = preprocess_d
        self.postprocess = postprocess
        self.embedding_src = embedding_src
        self.embedding_tgt = embedding_tgt
        self.proj_delta = proj_delta
        self.proj_tau = proj_tau
        self.flat = flat
        self.feature_length = feature_length

    def forward(self, src, tgt, src_enc_frac=None, tgt_enc_frac=None, src_mask=None, tgt_mask=None):
        # 1. Non-Stationary pre-processing & temporal stat calculation for encoder
        x_src, stats = self.preprocess_e(src)
        if src_enc_frac is not None and isinstance(self.embedding_src, SpatioTemporalCyclicEmbedding):
            x_src = self.embedding_src(x_src, src_enc_frac)
        else:
            x_src = self.embedding_src(x_src)

        # 2. Dynamic Attention scaling keys using statistics
        delta = self.proj_delta([src, stats[0]])
        log_tau = self.proj_tau([src, stats[1]])
        log_tau = 5.0 * torch.tanh(log_tau / 5.0)  # Bound mapping to prevent NaNs
        tau = torch.exp(log_tau)

        # 3. Forward encoder layers using NS keys
        memory = self.encoder(x_src, src_mask, delta=delta, tau=tau)

        # 4. Non-Stationary pre-processing & temporal stat calculation for decoder
        x_tgt, _ = self.preprocess_d(tgt)
        if tgt_enc_frac is not None and isinstance(self.embedding_tgt, SpatioTemporalCyclicEmbedding):
            x_tgt = self.embedding_tgt(x_tgt, tgt_enc_frac)
        else:
            x_tgt = self.embedding_tgt(x_tgt)
        
        if tgt_mask is None:
            tgt_mask = generate_causal_mask(x_tgt.size(1), self.flat, self.feature_length, x_tgt.device)

        # 5. Forward decoder layers using stationary cross-attention
        dec_out = self.decoder(x_tgt, memory, src_mask, tgt_mask)
        
        # 6. Restore temporal statistics
        out, var = self.postprocess(dec_out, stats)
        return [out, var]

    def predict(self, src, src_enc_frac=None, prediction_horizon=10):
        self.eval()
        batch_size = src.size(0)
        device = src.device
        coord_len_src = src.size(1)

        if src_enc_frac is None:
            src_enc_frac = torch.zeros(batch_size, coord_len_src, 2, device=device)

        # 1. Non-Stationary pre-processing & temporal stat calculation for encoder
        x_src, stats = self.preprocess_e(src)
        if isinstance(self.embedding_src, SpatioTemporalCyclicEmbedding):
            x_src = self.embedding_src(x_src, src_enc_frac)
        else:
            x_src = self.embedding_src(x_src)

        # 2. Dynamic Attention scaling keys using statistics
        delta = self.proj_delta([src, stats[0]])
        log_tau = self.proj_tau([src, stats[1]])
        log_tau = 5.0 * torch.tanh(log_tau / 5.0)
        tau = torch.exp(log_tau)

        # 3. Forward encoder layers using NS keys
        memory = self.encoder(x_src, delta=delta, tau=tau)

        # 4. Initialize decoder with last observed step
        decoder_input = src[:, -1:, :]
        dec_enc_frac = src_enc_frac[:, -1:, :]
        
        # Calculate time step delta from historical fractions
        if src_enc_frac.size(1) >= 2:
            time_delta = src_enc_frac[:, -1:, :] - src_enc_frac[:, -2:-1, :]
        else:
            time_delta = torch.zeros_like(src_enc_frac[:, -1:, :])

        predictions = []
        with torch.no_grad():
            for t in range(prediction_horizon):
                # 5. Non-Stationary pre-processing: normalize using historical statistics
                mean = stats[0]  # [Batch, 1, feature_length]
                std = stats[1]
                
                normalized_x = (decoder_input - mean) / std
                    
                if self.flat:
                    projected = []
                    for i in range(self.feature_length):
                        feat = normalized_x[:, :, i:i+1]
                        projected.append(self.preprocess_d.linears[i](feat))
                    stacked = torch.stack(projected, dim=2)
                    x_tgt = stacked.reshape(decoder_input.shape[0], -1, self.preprocess_d.d_model)
                else:
                    x_tgt = self.preprocess_d.linear(normalized_x)
                
                if isinstance(self.embedding_tgt, SpatioTemporalCyclicEmbedding):
                    x_tgt = self.embedding_tgt(x_tgt, dec_enc_frac)
                else:
                    x_tgt = self.embedding_tgt(x_tgt)

                tgt_len = decoder_input.size(1)
                if self.flat:
                    tgt_len = tgt_len * self.feature_length
                tgt_mask = generate_causal_mask(tgt_len, self.flat, self.feature_length, device)

                dec_out = self.decoder(x_tgt, memory, tgt_mask=tgt_mask)
                out_unnormalized, _ = self.postprocess(dec_out, stats)

                next_pred = out_unnormalized[:, -1:, :]

                predictions.append(next_pred)

                # Append predicted values and repeat coordinates
                decoder_input = torch.cat([decoder_input, next_pred], dim=1)
                next_frac = (dec_enc_frac[:, -1:, :] + time_delta) % 1.0
                dec_enc_frac = torch.cat([dec_enc_frac, next_frac], dim=1)

        predictions = torch.cat(predictions, dim=1)
        return predictions


# =====================================================================
# ### Repeating Encoder/Decoder Blocks for Seq2Seq ###
# =====================================================================

class Seq2SeqEncoder(nn.Module):
    """Stack of N standard stationary encoder layers for Encoder-Decoder architectures."""
    def __init__(self, layer, N):
        super(Seq2SeqEncoder, self).__init__()
        self.layers = clones(layer, N)
        self.norm = LayerNorm(layer.size)

    def forward(self, x, mask=None):
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x)


class Seq2SeqEncoderNS(nn.Module):
    """Stack of N non-stationary encoder layers for Encoder-Decoder architectures."""
    def __init__(self, layer, N):
        super(Seq2SeqEncoderNS, self).__init__()
        self.layers = clones(layer, N)
        self.norm = LayerNorm(layer.size)

    def forward(self, x, mask=None, delta=None, tau=None):
        for layer in self.layers:
            x = layer(x, mask, delta=delta, tau=tau)
        return self.norm(x)


class Seq2SeqDecoder(nn.Module):
    """Stack of N standard stationary decoder layers for Encoder-Decoder architectures."""
    def __init__(self, layer, N):
        super(Seq2SeqDecoder, self).__init__()
        self.layers = clones(layer, N)
        self.norm = LayerNorm(layer.size)

    def forward(self, x, memory, src_mask=None, tgt_mask=None):
        for layer in self.layers:
            x = layer(x, memory, src_mask, tgt_mask)
        return self.norm(x)


class Seq2SeqDecoderLayer(nn.Module):
    """Single standard stationary Decoder Layer with causal self-attention and cross-attention."""
    def __init__(self, size, self_attn, src_attn, feed_forward, dropout):
        super(Seq2SeqDecoderLayer, self).__init__()
        self.size = size
        self.self_attn = self_attn
        self.src_attn = src_attn
        self.feed_forward = feed_forward
        self.sublayer = clones(SublayerConnection(size, dropout), 3)

    def forward(self, x, memory, src_mask=None, tgt_mask=None):
        m = memory
        # 1. Causal self-attention
        x = self.sublayer[0](x, lambda x: self.self_attn(x, x, x, tgt_mask))
        # 2. Cross-attention querying the Encoder's outputs (memory)
        x = self.sublayer[1](x, lambda x: self.src_attn(x, m, m, src_mask))
        # 3. Positionwise Feed-Forward
        return self.sublayer[2](x, self.feed_forward)


# =====================================================================
# ### Dynamic Backbone Construction Factory ###
# =====================================================================

def make_model(
    is_decoder_only: bool = True,
    non_stationary: bool = True,
    flat: bool = True,
    history_length: int = 10,
    prediction_horizon: int = 10,
    feature_length: int = 7,
    N: int = 1,
    d_model: int = 256,
    d_ff: int = 1024,
    h: int = 8,
    dropout: float = 0.1,
    use_temporal_encodings: bool = True,
    normalization_method: str = "mean"
):
    """
    Dynamic factory compiling the 8 model combinations based on hyperparameter configurations.
    """
    c = copy.deepcopy
    attn = MultiHeadedAttention(h, d_model, dropout, flat=flat)
    ff = PositionwiseFeedForward(d_model, d_ff, dropout)

    # 1. Define Spatio-temporal cyclical embeddings or Relative fallbacks
    if use_temporal_encodings:
        embedding = SpatioTemporalCyclicEmbedding(d_model, dropout, feature_length=feature_length, flat=flat)
    else:
        embedding = RelativePositionalEncoding(d_model, dropout, feature_length=feature_length, flat=flat)

    # 2. Build model architecture based on structural flags
    if is_decoder_only:
        if non_stationary:
            # Build Non-Stationary Decoder-Only Model
            preprocess = NonStationaryPreProcess(d_model, feature_length=feature_length, flat=flat, normalization_method=normalization_method)
            postprocess = NonStationaryPostProcess(d_model, feature_length=feature_length, flat=flat, normalization_method=normalization_method)

            # Calculate dynamic delta and tau output dimension based on flattening
            delta_out = (feature_length * (history_length * feature_length)) if flat else history_length
            tau_out = (feature_length * feature_length) if flat else 1

            model = NSDecoderOnlyTransformer(
                decoder=DecoderNS(DecoderLayerNS(d_model, c(attn), c(ff), dropout), N),
                preprocess=preprocess,
                postprocess=postprocess,
                embedding=embedding,
                proj_delta=Projector(
                    history_length, feature_length, 
                    d_model, d_ff, delta_out, flat=flat
                ),
                proj_tau=Projector(
                    history_length, feature_length, 
                    d_model, d_ff, tau_out, flat=flat
                )
            )
        else:
            # Build Stationary Decoder-Only Model
            model = DecoderOnlyTransformer(
                decoder=Decoder(DecoderLayer(d_model, c(attn), c(ff), dropout), N),
                preprocess=PreProcess(d_model, feature_length=feature_length, flat=flat),
                postprocess=PostProcess(d_model, feature_length=feature_length, flat=flat),
                embedding=embedding
            )
    else:
        # Build Encoder-Decoder Model
        if non_stationary:
            # Build Non-Stationary Encoder-Decoder Model
            preprocess_e = NonStationaryPreProcess(d_model, feature_length=feature_length, flat=flat, normalization_method=normalization_method)
            preprocess_d = NonStationaryPreProcess(d_model, feature_length=feature_length, flat=flat, normalization_method=normalization_method)
            postprocess = NonStationaryPostProcess(d_model, feature_length=feature_length, flat=flat, normalization_method=normalization_method)

            # Calculate dynamic delta and tau output dimension based on flattening
            delta_out = (feature_length * (history_length * feature_length)) if flat else history_length
            tau_out = (feature_length * feature_length) if flat else 1

            # Build Seq2Seq Decoder Layer (cross-attention is kept standard stationary)
            decoder_layer = Seq2SeqDecoderLayer(d_model, c(attn), c(attn), c(ff), dropout)

            model = NSEncoderDecoderTransformer(
                encoder=Seq2SeqEncoderNS(DecoderLayerNS(d_model, c(attn), c(ff), dropout), N),
                decoder=Seq2SeqDecoder(decoder_layer, N),
                preprocess_e=preprocess_e,
                preprocess_d=preprocess_d,
                postprocess=postprocess,
                embedding_src=embedding,
                embedding_tgt=RelativePositionalEncoding(d_model, dropout, feature_length=feature_length, flat=flat),
                proj_delta=Projector(
                    history_length, feature_length, 
                    d_model, d_ff, delta_out, flat=flat
                ),
                proj_tau=Projector(
                    history_length, feature_length, 
                    d_model, d_ff, tau_out, flat=flat
                ),
                flat=flat,
                feature_length=feature_length
            )
        else:
            # Build Stationary Encoder-Decoder Model
            decoder_layer = Seq2SeqDecoderLayer(d_model, c(attn), c(attn), c(ff), dropout)

            model = EncoderDecoderTransformer(
                encoder=Seq2SeqEncoder(DecoderLayer(d_model, c(attn), c(ff), dropout), N),
                decoder=Seq2SeqDecoder(decoder_layer, N),
                preprocess_e=PreProcess(d_model, feature_length=feature_length, flat=flat),
                preprocess_d=PreProcess(d_model, feature_length=feature_length, flat=flat),
                postprocess=PostProcess(d_model, feature_length=feature_length, flat=flat),
                embedding_src=RelativePositionalEncoding(d_model, dropout, feature_length=feature_length, flat=flat),
                embedding_tgt=RelativePositionalEncoding(d_model, dropout, feature_length=feature_length, flat=flat),
                flat=flat,
                feature_length=feature_length
            )

    # 3. Xavier Initialization for stable initial gradient bounds
    for p in model.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)

    return model
