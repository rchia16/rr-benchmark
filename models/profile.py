"""Estimate an IMU profile from the current and preceding windows in the same run."""

from typing import Tuple

import torch
import torch.nn as nn

PROFILE_STATS_SCALAR_DIM = 8


class PatientProfileEncoder(nn.Module):
    """Map low-dimensional subject/window summary statistics into a profile vector."""

    def __init__(self, in_dim: int, profile_dim: int = 32, hidden_dim: int = 128):
        super().__init__()
        if int(in_dim) <= 0:
            raise ValueError(f"in_dim must be positive, got {in_dim}")
        if int(profile_dim) <= 0:
            raise ValueError(f"profile_dim must be positive, got {profile_dim}")
        if int(hidden_dim) <= 0:
            raise ValueError(f"hidden_dim must be positive, got {hidden_dim}")

        self.in_dim = int(in_dim)
        self.profile_dim = int(profile_dim)
        self.hidden_dim = int(hidden_dim)
        self.net = nn.Sequential(
            nn.Linear(self.in_dim, self.hidden_dim),
            nn.GELU(),
            nn.LayerNorm(self.hidden_dim),
            nn.Dropout(0.1),
            nn.Linear(self.hidden_dim, self.profile_dim),
        )

    def forward(self, stats: torch.Tensor) -> torch.Tensor:
        if stats.ndim == 1:
            stats = stats.unsqueeze(0)
        if stats.ndim != 2:
            raise ValueError(f"Expected stats with shape (B,D) or (D,), got {tuple(stats.shape)}")
        if stats.size(-1) != self.in_dim:
            raise ValueError(f"Expected stats last dim {self.in_dim}, got {stats.size(-1)}")
        return self.net(stats)


class ProfileFiLM(nn.Module):
    """Apply profile-conditioned affine modulation to token or pooled representations."""

    def __init__(self, profile_dim: int, d_model: int, scale: float = 0.1):
        super().__init__()
        if int(profile_dim) <= 0:
            raise ValueError(f"profile_dim must be positive, got {profile_dim}")
        if int(d_model) <= 0:
            raise ValueError(f"d_model must be positive, got {d_model}")
        self.profile_dim = int(profile_dim)
        self.d_model = int(d_model)
        self.scale = float(scale)
        self.to_gamma_beta = nn.Linear(self.profile_dim, 2 * self.d_model)

    def forward(self, h: torch.Tensor, profile: torch.Tensor) -> torch.Tensor:
        if profile.ndim == 1:
            profile = profile.unsqueeze(0)
        if profile.ndim != 2:
            raise ValueError(f"Expected profile with shape (B,D) or (D,), got {tuple(profile.shape)}")
        if profile.size(-1) != self.profile_dim:
            raise ValueError(
                f"Expected profile last dim {self.profile_dim}, got {profile.size(-1)}"
            )
        if h.ndim not in (2, 3):
            raise ValueError(f"Expected h with shape (B,D) or (B,T,D), got {tuple(h.shape)}")
        if h.size(0) != profile.size(0):
            raise ValueError(
                f"Batch mismatch between h ({h.size(0)}) and profile ({profile.size(0)})"
            )
        if h.size(-1) != self.d_model:
            raise ValueError(f"Expected h last dim {self.d_model}, got {h.size(-1)}")

        gamma, beta = self.to_gamma_beta(profile).chunk(2, dim=-1)
        gamma = 1.0 + self.scale * torch.tanh(gamma)
        beta = self.scale * torch.tanh(beta)

        if h.ndim == 3:
            gamma = gamma.unsqueeze(1)
            beta = beta.unsqueeze(1)

        return gamma * h + beta


def profile_stats_dim(latent_dim: int) -> int:
    """Return stats dimensionality for pooled latent size `latent_dim`."""
    if int(latent_dim) <= 0:
        raise ValueError(f"latent_dim must be positive, got {latent_dim}")
    return 2 * int(latent_dim) + PROFILE_STATS_SCALAR_DIM


def estimate_rr_from_predicted_stft(
    pred_logmag: torch.Tensor,
    br_fs: float = 18.0,
    return_confidence: bool = False,
) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
    """Estimate RR from reconstructed pressure log-STFT using the respiratory band."""
    if pred_logmag.ndim != 3:
        raise ValueError(f"Expected pred_logmag (B,T,F), got {tuple(pred_logmag.shape)}")

    n_freq = int(pred_logmag.size(-1))
    n_fft = max(2, 2 * (n_freq - 1))
    freqs = torch.fft.rfftfreq(n_fft, d=1.0 / float(br_fs)).to(pred_logmag.device)
    mask = (freqs >= 0.05) & (freqs <= 0.75)
    if not bool(mask.any()):
        rr = pred_logmag.new_zeros(pred_logmag.size(0))
        conf = pred_logmag.new_zeros(pred_logmag.size(0))
        return (rr, conf) if return_confidence else rr

    spectrum = pred_logmag.float().mean(dim=1)
    band = spectrum[:, mask].clamp_min(0.0)
    freqs_band = freqs[mask]
    local_idx = band.argmax(dim=1)
    rr_hz = freqs_band[local_idx]

    if band.size(1) >= 2:
        top2 = torch.topk(band, k=2, dim=1).values
        numerator = (top2[:, 0] - top2[:, 1]).clamp_min(0.0)
    else:
        numerator = band[:, 0].clamp_min(0.0)
    denom = band.sum(dim=1).clamp_min(1e-8)
    confidence = (numerator / denom).clamp(0.0, 1.0)
    rr = rr_hz * 60.0
    return (rr, confidence) if return_confidence else rr


def build_profile_stats(
    z: torch.Tensor,
    rr_aux: torch.Tensor,
    rr_stft: torch.Tensor,
    stft_conf: torch.Tensor,
) -> torch.Tensor:
    """Assemble the profile vector from pooled latents and RR summaries."""
    if z.ndim != 2:
        raise ValueError(f"Expected pooled latent z with shape (N,D), got {tuple(z.shape)}")

    rr_aux = rr_aux.reshape(-1)
    rr_stft = rr_stft.reshape(-1)
    stft_conf = stft_conf.reshape(-1)
    n = z.size(0)
    if rr_aux.numel() != n or rr_stft.numel() != n or stft_conf.numel() != n:
        raise ValueError(
            "Stats inputs must share the same number of windows: "
            f"z={n}, rr_aux={rr_aux.numel()}, rr_stft={rr_stft.numel()}, stft_conf={stft_conf.numel()}"
        )

    delta = rr_aux - rr_stft
    return torch.cat(
        [
            z.mean(dim=0),
            z.std(dim=0, unbiased=False),
            rr_aux.mean().view(1),
            rr_aux.std(unbiased=False).view(1),
            rr_stft.mean().view(1),
            rr_stft.std(unbiased=False).view(1),
            delta.mean().view(1),
            delta.std(unbiased=False).view(1),
            stft_conf.mean().view(1),
            stft_conf.std(unbiased=False).view(1),
        ],
        dim=0,
    )


class ProfileConditioner(nn.Module):
    """Generate additive Q/K/V conditioners from a low-dimensional profile vector."""

    def __init__(self, profile_dim: int, d_model: int, hidden_dim: int = 128):
        super().__init__()
        if int(profile_dim) <= 0:
            raise ValueError(f"profile_dim must be positive, got {profile_dim}")
        if int(d_model) <= 0:
            raise ValueError(f"d_model must be positive, got {d_model}")
        if int(hidden_dim) <= 0:
            raise ValueError(f"hidden_dim must be positive, got {hidden_dim}")
        self.profile_dim = int(profile_dim)
        self.d_model = int(d_model)
        self.hidden_dim = int(hidden_dim)
        self.net = nn.Sequential(
            nn.LayerNorm(self.profile_dim),
            nn.Linear(self.profile_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, 3 * self.d_model),
        )

    def forward(self, profile: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if profile.ndim == 1:
            profile = profile.unsqueeze(0)
        if profile.ndim != 2:
            raise ValueError(f"Expected profile with shape (B,D) or (D,), got {tuple(profile.shape)}")
        if profile.size(-1) != self.profile_dim:
            raise ValueError(
                f"Expected profile last dim {self.profile_dim}, got {profile.size(-1)}"
            )
        cq, ck, cv = self.net(profile).chunk(3, dim=-1)
        return cq, ck, cv
