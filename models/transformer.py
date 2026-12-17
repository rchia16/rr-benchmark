"""STFT Transformer shared by the Direct, reference-supervised and F0 models."""

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .profile import PatientProfileEncoder, ProfileConditioner, ProfileFiLM, profile_stats_dim


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 4096):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class DepthwiseTemporalTokenMixer(nn.Module):
    """Lightweight local temporal mixer for projected IMU STFT tokens."""

    def __init__(self, d_model: int, kernel_size: int = 5, dropout: float = 0.1):
        super().__init__()
        if int(kernel_size) < 1 or int(kernel_size) % 2 == 0:
            raise ValueError(f"kernel_size must be a positive odd integer, got {kernel_size}")
        padding = int(kernel_size) // 2
        self.norm = nn.LayerNorm(d_model)
        self.depthwise = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=int(kernel_size),
            padding=padding,
            groups=d_model,
        )
        self.pointwise = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        y = self.norm(x).transpose(1, 2)
        y = self.depthwise(y)
        y = F.gelu(self.pointwise(y)).transpose(1, 2)
        return residual + self.dropout(y)


class ResidualIMUTemporalMixer(nn.Module):
    """Small residual temporal mixer on raw IMU before STFT tokenisation."""

    def __init__(
        self,
        channels: int,
        hidden: int = 32,
        layers: int = 2,
        alpha: float = 0.05,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.channels = int(channels)
        self.hidden = int(hidden)
        self.layers_n = int(layers)
        self.alpha = float(alpha)
        blocks: list[nn.Module] = [
            nn.Conv1d(self.channels, self.hidden, kernel_size=1),
            nn.GELU(),
        ]
        for i in range(max(1, self.layers_n)):
            dilation = i + 1
            blocks.extend(
                [
                    nn.GroupNorm(1, self.hidden),
                    nn.Conv1d(
                        self.hidden,
                        self.hidden,
                        kernel_size=5,
                        padding=2 * dilation,
                        dilation=dilation,
                        groups=max(1, self.hidden),
                    ),
                    nn.GELU(),
                    nn.Dropout(float(dropout)),
                    nn.Conv1d(self.hidden, self.hidden, kernel_size=1),
                    nn.GELU(),
                ]
            )
        blocks.append(nn.Conv1d(self.hidden, self.channels, kernel_size=1))
        self.net = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"Expected x with shape (B,T,C), got {tuple(x.shape)}")
        if x.size(-1) != self.channels:
            raise ValueError(f"Expected {self.channels} IMU channels, got {x.size(-1)}")
        y = self.net(x.transpose(1, 2)).transpose(1, 2)
        if y.size(1) != x.size(1):
            y = F.interpolate(
                y.transpose(1, 2),
                size=x.size(1),
                mode="linear",
                align_corners=False,
            ).transpose(1, 2)
        return x + float(self.alpha) * y


class TinyIMU2PressureViT(nn.Module):
    def __init__(self, input_channels=6, profile=False):
        super().__init__()
        self.input_channels = input_channels
        self.d_model = 128
        self.n_fft, self.hop_length, self.win_length = 256, 64, 256
        self.pressure_freq_bins = self.n_fft // 2 + 1
        self.raw_tcn_mixer = ResidualIMUTemporalMixer(input_channels)
        # The original lazy projection is initialized on the first forward pass.
        self.spec_proj = None
        self.pos = PositionalEncoding(128)
        layer = nn.TransformerEncoderLayer(128, 8, 256, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.dec_rnn = nn.GRU(128, 128, batch_first=True)
        self.pressure_mag_head = nn.Sequential(
            nn.LayerNorm(128), nn.Linear(128, 128), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(128, self.pressure_freq_bins),
        )
        self.imu_token_mixer = DepthwiseTemporalTokenMixer(128)
        self.rr_head = nn.Sequential(
            nn.LayerNorm(128), nn.Linear(128, 128), nn.GELU(), nn.Dropout(0.1), nn.Linear(128, 1)
        )
        # These parameters preserve the original initialization order and saved state keys.
        self.rr_fusion_head = nn.Sequential(
            nn.LayerNorm(256), nn.Linear(256, 128), nn.GELU(), nn.Dropout(0.1), nn.Linear(128, 1)
        )
        self.pressure_pos = PositionalEncoding(128)
        pressure_layer = nn.TransformerEncoderLayer(128, 8, 256, batch_first=True, norm_first=True)
        self.pressure_encoder = nn.TransformerEncoder(pressure_layer, 1, enable_nested_tensor=False)
        if profile:
            self.profile_encoder = PatientProfileEncoder(profile_stats_dim(128))
            self.profile_film_tokens = ProfileFiLM(32, 128)
            self.profile_film_pooled = ProfileFiLM(32, 128)
            self.profile_qkv_conditioners = nn.ModuleDict({"1": ProfileConditioner(32, 128)})

    def _conditioned_encoder(self, h, profile):
        for i, layer in enumerate(self.encoder.layers):
            x = layer.norm1(h)
            attention, _ = layer.self_attn(x, x, x, need_weights=False, average_attn_weights=False)
            if str(i) in self.profile_qkv_conditioners:
                q, k, v = self.profile_qkv_conditioners[str(i)](profile)
                conditioned, _ = layer.self_attn(
                    x + q.unsqueeze(1), x + k.unsqueeze(1), x + v.unsqueeze(1),
                    need_weights=True, average_attn_weights=False,
                )
                attention = attention + 0.01 * (conditioned - attention)
            h = h + layer.dropout1(attention)
            z = layer.activation(layer.linear1(layer.norm2(h)))
            h = h + layer.dropout2(layer.linear2(layer.dropout(z)))
        return self.profile_film_tokens(h, profile)

    def _imu_stft_tokens(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"Expected IMU tensor (B,T,C), got {tuple(x.shape)}")
        if x.size(1) < x.size(2):
            x = x.transpose(1, 2)

        b, _, c = x.shape
        if c != self.input_channels:
            raise ValueError(f"Expected {self.input_channels} channels, got {c}")
        if self.raw_tcn_mixer is not None:
            x = self.raw_tcn_mixer(x)

        x = x.transpose(1, 2)
        window = torch.hann_window(self.win_length, device=x.device)
        mags = []
        for ch in range(c):
            spec = torch.stft(
                x[:, ch],
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.win_length,
                window=window,
                return_complex=True,
            )
            mags.append(spec.abs().unsqueeze(1))
        mag = torch.cat(mags, dim=1)
        b, c, f, tf = mag.shape
        feat = mag.reshape(b, c * f, tf).transpose(1, 2)

        if self.spec_proj is None:
            self.spec_proj = nn.Linear(c * f, self.d_model).to(x.device)
        return feat

    def _pressure_stft_tokens(self, y: torch.Tensor) -> torch.Tensor:
        if y.ndim == 3:
            y = y.squeeze(-1)
        if y.ndim != 2:
            raise ValueError(f"Expected pressure tensor (B,T) or (B,T,1), got {tuple(y.shape)}")

        t = y.size(1)
        n_fft = min(self.n_fft, t)
        win_length = min(self.win_length, t)
        hop_length = min(self.hop_length, max(1, win_length // 4))
        window = torch.hann_window(win_length, device=y.device)

        spec = torch.stft(
            y,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            window=window,
            return_complex=True,
        ).abs()
        return torch.log1p(spec).transpose(1, 2)


    def pressure_stft_target(self, y: torch.Tensor, target_tokens: Optional[int] = None) -> torch.Tensor:
        target = self._pressure_stft_tokens(y)
        if target_tokens is not None and target.size(1) != target_tokens:
            target = F.interpolate(
                target.transpose(1, 2),
                size=target_tokens,
                mode="linear",
                align_corners=False,
            ).transpose(1, 2)
        if target.size(-1) != self.pressure_freq_bins:
            target = F.interpolate(
                target.transpose(1, 2),
                size=self.pressure_freq_bins,
                mode="linear",
                align_corners=False,
            ).transpose(1, 2)
        return target


    def forward(self, x, profile_stats=None):
        # Compute the profile first to preserve the original dropout draw order.
        profile = self.profile_encoder(profile_stats) if profile_stats is not None else None
        tokens = self._imu_stft_tokens(x)
        h = self.pos(self.imu_token_mixer(self.spec_proj(tokens)))
        if profile_stats is None:
            h = self.encoder(h)
        else:
            h = self._conditioned_encoder(h, profile)
        decoded, _ = self.dec_rnn(h)
        pressure = F.softplus(self.pressure_mag_head(decoded))
        pooled = h.mean(dim=1)
        if profile_stats is not None:
            pooled = self.profile_film_pooled(pooled, profile)
        return pressure, self.rr_head(pooled).squeeze(-1), h
