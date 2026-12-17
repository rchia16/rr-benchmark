"""Common prediction and embedding interface for the ten neural estimators."""

from dataclasses import dataclass

import torch
from torch import nn

from .baselines import (
    CNNGRURR, ContextDynamicsTCNRR, InceptionTimeRR, PatchTSTRR, ResNet1DRR, STFTCNNRR, TCNRR,
)
from .profile import build_profile_stats, estimate_rr_from_predicted_stft
from .transformer import TinyIMU2PressureViT


NEURAL_CANDIDATES = (
    "inceptiontime",
    "resnet1d",
    "patchtst",
    "tcn",
    "cnn_gru",
    "stft_cnn",
    "imu_rr",
    "imu_pressure_rr",
    "f0",
    "tcn_dynamics",
)


@dataclass
class CandidateOutput:
    prediction: torch.Tensor
    latent: torch.Tensor
    pressure_stft: torch.Tensor | None = None


class CandidateModel(nn.Module):
    def __init__(self, name: str, input_channels: int = 6):
        super().__init__()
        self.name = name
        if name == "inceptiontime":
            self.network = InceptionTimeRR(in_ch=input_channels)
        elif name == "resnet1d":
            self.network = ResNet1DRR(in_ch=input_channels)
        elif name == "patchtst":
            self.network = PatchTSTRR(in_ch=input_channels)
        elif name == "tcn":
            self.network = TCNRR(in_ch=input_channels)
        elif name == "cnn_gru":
            self.network = CNNGRURR(in_ch=input_channels)
        elif name == "stft_cnn":
            self.network = STFTCNNRR(in_ch=input_channels)
        elif name == "tcn_dynamics":
            self.network = ContextDynamicsTCNRR(in_ch=input_channels)
        elif name in {"imu_rr", "imu_pressure_rr", "f0"}:
            self.network = TinyIMU2PressureViT(input_channels, profile=name == "f0")
        else:
            raise ValueError(f"Unknown model {name!r}")

    def forward(self, x: torch.Tensor, context: torch.Tensor, context_mask: torch.Tensor) -> CandidateOutput:
        if self.name == "tcn_dynamics":
            output = self.network(x.transpose(1, 2), context, context_mask)
            return CandidateOutput(output.pred, output.emb)
        if self.name in {"inceptiontime", "resnet1d", "patchtst", "tcn", "cnn_gru", "stft_cnn"}:
            output = self.network(x.transpose(1, 2))
            return CandidateOutput(output.pred, output.emb)
        if self.name in {"imu_rr", "imu_pressure_rr"}:
            pressure_stft, prediction, hidden = self.network(x)
            return CandidateOutput(prediction, hidden.mean(dim=1), pressure_stft=pressure_stft)

        batch, windows, steps, channels = context.shape
        flat_context = context.reshape(batch * windows, steps, channels)
        raw_stft, raw_rr, raw_hidden = self.network(flat_context)
        stft_rr, confidence = estimate_rr_from_predicted_stft(raw_stft, return_confidence=True)
        pooled = raw_hidden.mean(dim=1)
        profile_stats = []
        for row in range(batch):
            valid = context_mask[row]
            sl = slice(row * windows, (row + 1) * windows)
            profile_stats.append(
                build_profile_stats(pooled[sl][valid], raw_rr[sl][valid], stft_rr[sl][valid], confidence[sl][valid])
            )
        stats = torch.stack(profile_stats)
        pressure_stft, prediction, hidden = self.network(x, profile_stats=stats)
        return CandidateOutput(prediction, hidden.mean(dim=1), pressure_stft=pressure_stft)
