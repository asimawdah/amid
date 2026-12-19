"""Optional temporal multi-task neural model for Arabic music analysis.

A source checkout contains the architecture only, not trained weights. Training
requires a curated, rights-cleared, frame-annotated corpus.
"""

from __future__ import annotations

from typing import Any

try:
    import torch
    from torch import nn
except ImportError:
    torch = None
    nn = None


if nn is not None:
    class ChannelLayerNorm(nn.Module):
        """Normalize channels independently at each frame (padding-safe)."""

        def __init__(self, channels: int):
            super().__init__()
            self.norm = nn.LayerNorm(channels)

        def forward(self, value):
            return self.norm(value.transpose(1, 2)).transpose(1, 2)


    class ResidualTemporalBlock(nn.Module):
        def __init__(self, channels: int, dilation: int = 1):
            super().__init__()
            self.layers = nn.Sequential(
                nn.Conv1d(
                    channels, channels, kernel_size=5,
                    padding=2 * dilation, dilation=dilation
                ),
                ChannelLayerNorm(channels),
                nn.GELU(),
                nn.Dropout(0.15),
                nn.Conv1d(channels, channels, kernel_size=1),
                ChannelLayerNorm(channels),
            )
            self.activation = nn.GELU()

        def forward(self, value):
            return self.activation(value + self.layers(value))


    class ArabicSequenceModel(nn.Module):
        """Frame-wise maqam/jins/ornament heads plus clip-level iqa' head."""

        def __init__(
            self,
            feature_dim: int,
            *,
            maqam_classes: int,
            jins_classes: int,
            ornament_classes: int,
            modulation_classes: int,
            percussion_classes: int,
            iqa_classes: int,
            hidden_channels: int = 128,
        ):
            super().__init__()
            self.feature_dim = feature_dim
            self.input_projection = nn.Sequential(
                nn.Conv1d(feature_dim, hidden_channels, kernel_size=5, padding=2),
                ChannelLayerNorm(hidden_channels),
                nn.GELU(),
            )
            self.temporal = nn.Sequential(
                ResidualTemporalBlock(hidden_channels, dilation=1),
                ResidualTemporalBlock(hidden_channels, dilation=2),
                ResidualTemporalBlock(hidden_channels, dilation=4),
            )
            self.maqam_head = nn.Conv1d(hidden_channels, max(1, maqam_classes), 1)
            self.jins_head = nn.Conv1d(hidden_channels, max(1, jins_classes), 1)
            self.ornament_head = nn.Conv1d(hidden_channels, max(1, ornament_classes), 1)
            self.modulation_head = nn.Conv1d(hidden_channels, max(1, modulation_classes), 1)
            self.percussion_head = nn.Conv1d(hidden_channels, max(1, percussion_classes), 1)
            self.beat_head = nn.Conv1d(hidden_channels, 1, 1)
            self.downbeat_head = nn.Conv1d(hidden_channels, 1, 1)
            self.pitch_midi_head = nn.Conv1d(hidden_channels, 1, 1)
            self.iqa_head = nn.Linear(hidden_channels, max(1, iqa_classes))

        def forward(self, features, lengths=None):
            # Input [batch, frames, features]; sequence outputs [batch, frames, classes].
            hidden = self.input_projection(features.transpose(1, 2))
            if lengths is None:
                hidden = self.temporal(hidden)
                pooled = hidden.mean(dim=-1)
            else:
                positions = torch.arange(hidden.shape[-1], device=hidden.device).unsqueeze(0)
                mask = positions < lengths.to(hidden.device).unsqueeze(1)
                weights = mask.unsqueeze(1).to(hidden.dtype)
                # Mask after every temporal block: padded activations generated
                # near the boundary must not leak back into valid frames in a
                # later dilated convolution.
                hidden = hidden * weights
                for block in self.temporal:
                    hidden = block(hidden) * weights
                pooled = hidden.sum(dim=-1) / weights.sum(dim=-1).clamp_min(1.0)
            return {
                "maqam": self.maqam_head(hidden).transpose(1, 2),
                "jins": self.jins_head(hidden).transpose(1, 2),
                "ornament": self.ornament_head(hidden).transpose(1, 2),
                "modulation": self.modulation_head(hidden).transpose(1, 2),
                "percussion": self.percussion_head(hidden).transpose(1, 2),
                "beat": self.beat_head(hidden).squeeze(1),
                "downbeat": self.downbeat_head(hidden).squeeze(1),
                "pitch_midi": self.pitch_midi_head(hidden).squeeze(1),
                "iqa": self.iqa_head(pooled),
            }
else:
    class ArabicSequenceModel:  # pragma: no cover
        def __init__(self, *args: Any, **kwargs: Any):
            raise RuntimeError(
                "The Arabic model requires PyTorch. Install midi-transformer[arabic-ml]."
            )
