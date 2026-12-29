"""Encoder frame CNN1D yang diikuti classifier temporal GRU.

Input berbentuk ``[B, T, 3, 21]``: batch, waktu, channel xyz, 21 landmark.
Setiap frame di-encode oleh CNN yang sama; sequence ``[B, T, D]`` hasilnya
masuk ke GRU batch-first, lalu hidden state valid terakhir masuk ke classifier
linear yang mengembalikan logits ``[B, num_classes]``.

Nama modul dan parameter sama persis dengan implementasi sebelumnya:
``frame_encoder.features``, ``embedding_drop``, ``gru``, ``classifier``.
Checkpoint lama bisa dimuat dengan ``strict=True``.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

from src.features.hand_geometry import HAND_GEOMETRY_DIM, extract_hand_geometry
from src.models.cnn1d import CNN1DFrameEncoder, _activation_layer


class CNN1DGRUClassifier(nn.Module):
    """Klasifikasikan sequence landmark berbentuk ``[B, T, 3, 21]``."""

    def __init__(
        self,
        num_classes: int,
        input_channels: int = 3,
        landmark_count: int = 21,
        embedding_dim: int = 16,
        gru_hidden_size: int = 32,
        gru_num_layers: int = 1,
        gru_dropout: float = 0.0,
        bidirectional: bool = False,
        head_dropout: float = 0.4,
        embedding_dropout: float = 0.4,
        wrist_trajectory_dim: int = 0,
        activation: str = "relu",
        encoder_pooling: str = "avg",
        hand_geometry: bool = False,
        cnn_channels: Sequence[int] = (32,),
        head_variant: str = "baseline",
        geometry_dim: int = HAND_GEOMETRY_DIM,
        geometry_projection_dim: int | None = None,
    ) -> None:
        super().__init__()
        if num_classes < 2:
            raise ValueError("num_classes minimal 2.")
        if input_channels <= 0 or landmark_count <= 0:
            raise ValueError("input_channels dan landmark_count harus positif.")
        if embedding_dim <= 0 or gru_hidden_size <= 0 or gru_num_layers <= 0:
            raise ValueError(
                "embedding_dim, gru_hidden_size, dan gru_num_layers harus positif."
            )
        if not 0.0 <= gru_dropout < 1.0:
            raise ValueError("gru_dropout harus di rentang [0, 1).")
        if not 0.0 <= head_dropout < 1.0:
            raise ValueError("head_dropout harus di rentang [0, 1).")
        if not 0.0 <= embedding_dropout < 1.0:
            raise ValueError("embedding_dropout harus di rentang [0, 1).")
        if wrist_trajectory_dim not in {0, 3}:
            raise ValueError("wrist_trajectory_dim harus 0 atau 3.")
        if head_variant not in {"baseline", "gap_bn_dropout"}:
            raise ValueError("head_variant harus 'baseline' atau 'gap_bn_dropout'.")
        if hand_geometry and (landmark_count != 21 or input_channels < 3):
            raise ValueError(
                "hand_geometry butuh 21 landmark dan minimal 3 input channel posisi."
            )
        if hand_geometry and int(geometry_dim) != HAND_GEOMETRY_DIM:
            raise ValueError(f"geometry_dim harus {HAND_GEOMETRY_DIM}.")

        self.num_classes = num_classes
        self.input_channels = input_channels
        self.landmark_count = landmark_count
        self.embedding_dim = embedding_dim
        self.gru_hidden_size = gru_hidden_size
        self.gru_num_layers = gru_num_layers
        self.bidirectional = bidirectional
        self.wrist_trajectory_dim = wrist_trajectory_dim
        self.encoder_pooling = str(encoder_pooling).strip().lower()
        self.hand_geometry = bool(hand_geometry)
        self.head_variant = head_variant
        self.cnn_channels = tuple(int(c) for c in cnn_channels)
        self.geometry_dim = HAND_GEOMETRY_DIM if self.hand_geometry else 0
        self.geometry_projection_dim = (
            None if geometry_projection_dim is None else int(geometry_projection_dim)
        )

        self.frame_encoder = CNN1DFrameEncoder(
            input_channels=input_channels,
            embedding_dim=embedding_dim,
            expected_sequence_length=landmark_count,
            activation=activation,
            pooling=self.encoder_pooling,
            cnn_channels=self.cnn_channels,
        )
        if self.hand_geometry and self.geometry_projection_dim is not None:
            if self.geometry_projection_dim <= 0:
                raise ValueError("geometry_projection_dim harus positif.")
            self.geometry_projection: nn.Module | None = nn.Sequential(
                nn.Linear(self.geometry_dim, self.geometry_projection_dim),
                _activation_layer(activation),
            )
            gru_geo_dim = self.geometry_projection_dim
        else:
            self.geometry_projection = None
            gru_geo_dim = self.geometry_dim

        # Dengan satu layer rekuren, PyTorch mematikan ``gru_dropout``; embedding
        # dropout adalah regularizer yang benar-benar bekerja di cabang temporal.
        self.embedding_drop = nn.Dropout(p=embedding_dropout)
        self.gru = nn.GRU(
            input_size=embedding_dim + wrist_trajectory_dim + gru_geo_dim,
            hidden_size=gru_hidden_size,
            num_layers=gru_num_layers,
            batch_first=True,
            dropout=gru_dropout if gru_num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        directions = 2 if bidirectional else 1
        head_in = gru_hidden_size * directions
        self.classifier = (
            nn.Sequential(
                nn.BatchNorm1d(head_in),
                nn.Dropout(p=head_dropout),
                nn.Linear(head_in, num_classes),
            )
            if head_variant == "gap_bn_dropout"
            else nn.Sequential(
                nn.Dropout(p=head_dropout),
                nn.Linear(head_in, num_classes),
            )
        )

    def _validate_sequence(
        self,
        inputs: torch.Tensor,
        lengths: torch.Tensor | Sequence[int] | None,
    ) -> torch.Tensor | None:
        if inputs.ndim != 4:
            raise ValueError(
                "CNN1DGRUClassifier butuh [batch, time, channels, landmarks]; "
                f"diterima bentuk {tuple(inputs.shape)}."
            )
        batch_size, time_steps, channels, landmarks = inputs.shape
        if batch_size == 0 or time_steps == 0:
            raise ValueError("Batch size dan sequence length tidak boleh nol.")
        if channels != self.input_channels or landmarks != self.landmark_count:
            raise ValueError(
                f"Butuh setiap frame berbentuk [{self.input_channels}, "
                f"{self.landmark_count}], diterima [{channels}, {landmarks}]."
            )
        if not inputs.is_floating_point():
            raise TypeError("Input model harus tensor dengan dtype floating-point.")
        if not torch.isfinite(inputs).all():
            raise ValueError("Input sequence mengandung NaN atau nilai tak hingga.")
        if lengths is None:
            return None

        valid_lengths = torch.as_tensor(lengths, dtype=torch.long, device="cpu")
        if valid_lengths.ndim != 1 or valid_lengths.numel() != batch_size:
            raise ValueError(
                "lengths harus berisi satu panjang sequence per item batch."
            )
        if torch.any(valid_lengths <= 0) or torch.any(valid_lengths > time_steps):
            raise ValueError(
                "Setiap panjang sequence harus antara 1 dan panjang waktu padded."
            )
        return valid_lengths

    def forward(
        self,
        inputs: torch.Tensor,
        lengths: torch.Tensor | Sequence[int] | None = None,
        wrist_trajectory: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Kembalikan logits class ``[B, num_classes]``."""
        valid_lengths = self._validate_sequence(inputs, lengths)
        batch_size, time_steps, channels, landmarks = inputs.shape

        frames = inputs.reshape(batch_size * time_steps, channels, landmarks)
        embeddings = self.frame_encoder(frames).reshape(
            batch_size, time_steps, self.embedding_dim
        )

        if self.wrist_trajectory_dim:
            if wrist_trajectory is None or tuple(wrist_trajectory.shape) != (
                batch_size,
                time_steps,
                self.wrist_trajectory_dim,
            ):
                raise ValueError(
                    "Model ini butuh wrist_trajectory berbentuk "
                    f"[batch, time, {self.wrist_trajectory_dim}]."
                )
            if not wrist_trajectory.is_floating_point():
                raise TypeError("Wrist trajectory harus tensor floating-point.")
            if not torch.isfinite(wrist_trajectory).all():
                raise ValueError(
                    "Wrist trajectory mengandung NaN atau nilai tak hingga."
                )
            trajectory = wrist_trajectory.to(
                device=inputs.device, dtype=embeddings.dtype
            )
            if valid_lengths is not None:
                valid_steps = (
                    torch.arange(time_steps, device=inputs.device)[None, :]
                    < valid_lengths.to(inputs.device)[:, None]
                )
                trajectory = trajectory * valid_steps.unsqueeze(-1)
            embeddings = torch.cat((embeddings, trajectory), dim=-1)
        elif wrist_trajectory is not None:
            raise ValueError(
                "wrist_trajectory diberikan ke model yang tidak memakainya."
            )

        if self.hand_geometry:
            geometry = extract_hand_geometry(inputs[:, :, :3, :]).to(
                device=inputs.device, dtype=embeddings.dtype
            )
            if valid_lengths is not None:
                valid_steps = (
                    torch.arange(time_steps, device=inputs.device)[None, :]
                    < valid_lengths.to(inputs.device)[:, None]
                )
                geometry = geometry * valid_steps.unsqueeze(-1)
            if self.geometry_projection is not None:
                geometry = self.geometry_projection(
                    geometry.reshape(batch_size * time_steps, -1)
                ).reshape(batch_size, time_steps, -1)
            embeddings = torch.cat((embeddings, geometry), dim=-1)

        embeddings = self.embedding_drop(embeddings)

        if valid_lengths is None:
            _, hidden = self.gru(embeddings)
        else:
            packed = pack_padded_sequence(
                embeddings,
                valid_lengths,
                batch_first=True,
                enforce_sorted=False,
            )
            _, hidden = self.gru(packed)

        directions = 2 if self.bidirectional else 1
        hidden = hidden.reshape(
            self.gru_num_layers,
            directions,
            batch_size,
            self.gru_hidden_size,
        )[-1]
        final_state = (
            torch.cat((hidden[0], hidden[1]), dim=1)
            if self.bidirectional
            else hidden[0]
        )
        if (
            self.head_variant == "gap_bn_dropout"
            and self.training
            and final_state.shape[0] == 1
        ):
            batch_norm = self.classifier[0]
            was_training = batch_norm.training
            try:
                batch_norm.eval()
                return self.classifier(final_state)
            finally:
                batch_norm.train(was_training)
        return self.classifier(final_state)
