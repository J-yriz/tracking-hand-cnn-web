"""Encoder konvolusi 1D ringkas untuk satu frame tangan MediaPipe.

Satu frame berbentuk ``[3, 21]``: channel x/y/z untuk 21 landmark. Urutan
landmark adalah sumbu spasial, bukan waktu. Satu Conv1d + pooling menghasilkan
satu vektor embedding per frame; GRU di ``cnn1d_gru`` memakai embedding itu
sepanjang waktu.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn


SUPPORTED_ENCODER_POOLING = ("avg", "spatial")


def _activation_layer(activation: str) -> nn.Module:
    """Bangun activation dari config; nama yang tidak dikenal langsung error."""
    if activation == "relu":
        return nn.ReLU()
    if activation == "leaky_relu":
        return nn.LeakyReLU(negative_slope=0.01)
    raise ValueError(
        f"Activation tidak didukung {activation!r}; pilih 'relu' atau 'leaky_relu'."
    )


def _make_feature_layers(
    input_channels: int,
    hidden_channels: int,
    activation: str = "relu",
) -> nn.Sequential:
    """Conv1d(k=3, p=1) + activation + global average pool atas landmark."""
    return nn.Sequential(
        nn.Conv1d(
            in_channels=input_channels,
            out_channels=hidden_channels,
            kernel_size=3,
            padding=1,
        ),
        _activation_layer(activation),
        nn.AdaptiveAvgPool1d(1),
    )


def _validate_input(
    inputs: torch.Tensor,
    input_channels: int,
    expected_sequence_length: int | None,
) -> None:
    if inputs.ndim != 3:
        raise ValueError(
            "CNN1D butuh [batch, channels, sequence_length]; "
            f"diterima bentuk {tuple(inputs.shape)}."
        )
    if inputs.shape[0] == 0 or inputs.shape[2] == 0:
        raise ValueError("Batch size dan sequence length tidak boleh nol.")
    if inputs.shape[1] != input_channels:
        raise ValueError(
            f"Butuh {input_channels} input channel, diterima {inputs.shape[1]}."
        )
    if (
        expected_sequence_length is not None
        and inputs.shape[2] != expected_sequence_length
    ):
        raise ValueError(
            f"Butuh sequence length {expected_sequence_length}, "
            f"diterima {inputs.shape[2]}."
        )
    if not inputs.is_floating_point():
        raise TypeError("Input model harus tensor dengan dtype floating-point.")
    if not torch.isfinite(inputs).all():
        raise ValueError("Input frame mengandung NaN atau nilai tak hingga.")


class CNN1DFrameEncoder(nn.Module):
    """Encode satu frame dari ``[batch, 3, 21]`` menjadi ``[batch, embedding_dim]``."""

    def __init__(
        self,
        input_channels: int = 3,
        embedding_dim: int = 16,
        expected_sequence_length: int = 21,
        activation: str = "relu",
        pooling: str = "avg",
        cnn_channels: Sequence[int] = (32,),
    ) -> None:
        super().__init__()
        if input_channels <= 0 or embedding_dim <= 0 or expected_sequence_length <= 0:
            raise ValueError(
                "Input channel, embedding dimension, dan length CNN harus positif."
            )
        channels = tuple(int(c) for c in cnn_channels)
        if not channels or any(c <= 0 for c in channels):
            raise ValueError("cnn_channels harus berisi integer positif.")
        pooling_mode = str(pooling).strip().lower()
        if pooling_mode not in SUPPORTED_ENCODER_POOLING:
            raise ValueError(
                f"encoder_pooling tidak didukung {pooling!r}; pilih salah satu dari "
                f"{SUPPORTED_ENCODER_POOLING}."
            )
        self.input_channels = input_channels
        self.embedding_dim = embedding_dim
        self.expected_sequence_length = expected_sequence_length
        self.activation = activation
        self.pooling = pooling_mode
        self.cnn_channels = channels
        if pooling_mode == "avg":
            self.features = _make_feature_layers(
                input_channels, embedding_dim, activation
            )
        else:
            blocks: list[nn.Module] = []
            in_ch = input_channels
            for out_ch in channels:
                blocks.extend(
                    [
                        nn.Conv1d(
                            in_channels=in_ch,
                            out_channels=out_ch,
                            kernel_size=3,
                            padding=1,
                        ),
                        _activation_layer(activation),
                    ]
                )
                in_ch = out_ch
            blocks.extend(
                [
                    nn.Flatten(start_dim=1),
                    nn.Linear(channels[-1] * expected_sequence_length, embedding_dim),
                    _activation_layer(activation),
                ]
            )
            self.features = nn.Sequential(*blocks)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        _validate_input(inputs, self.input_channels, self.expected_sequence_length)
        output = self.features(inputs)
        return output.squeeze(-1) if self.pooling == "avg" else output
