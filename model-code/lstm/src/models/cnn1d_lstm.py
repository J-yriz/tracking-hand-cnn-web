"""CNN1D frame encoder + 37-feature GPU hand geometry + LSTM gesture classifier.

Layer structure on spatial mode is 100% identical to CNN1DGRUClassifier except
for the recurrent cell (nn.LSTM vs nn.GRU):
  Conv1d(6 -> 32, k=3, p=1) -> LeakyReLU(0.01) -> Flatten -> Linear(672, 64)
  -> LeakyReLU(0.01) -> concat 37-d hand geometry -> Dropout(0.4) -> nn.LSTM
  -> classifier head (gap_bn_dropout or baseline).
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

from src.features.hand_geometry import HAND_GEOMETRY_DIM, extract_hand_geometry


def _activation_layer(activation: str) -> nn.Module:
    name = str(activation).strip().lower()
    if name == "relu":
        return nn.ReLU()
    if name == "leaky_relu":
        return nn.LeakyReLU(negative_slope=0.01)
    raise ValueError(
        f"Unsupported activation {activation!r}; choose 'relu' or 'leaky_relu'."
    )


class CNN1DFrameEncoder(nn.Module):
    """Encode one landmark frame ``[B, C, 21]`` into ``[B, feature_dim]``.

    On ``spatial`` mode with ``cnn_channels=(32,)``:
    ``Conv1d(C -> 32, k=3, p=1) -> LeakyReLU(0.01) -> Flatten -> Linear(672, 64)
    -> LeakyReLU(0.01)`` (identical to GRU's CNN1DFrameEncoder).
    """

    def __init__(
        self,
        cnn_channels: Sequence[int] = (32,),
        feature_dim: int = 64,
        landmark_count: int = 21,
        coordinate_dimensions: int = 6,
        activation: str = "leaky_relu",
        encoder_pooling: str = "spatial",
    ) -> None:
        super().__init__()
        channels = tuple(int(channel) for channel in cnn_channels)
        if not channels or any(channel <= 0 for channel in channels):
            raise ValueError("cnn_channels must contain positive integers.")
        if feature_dim <= 0 or landmark_count <= 0 or coordinate_dimensions <= 0:
            raise ValueError(
                "feature_dim, landmark_count, and coordinate_dimensions must be positive."
            )
        pooling_mode = str(encoder_pooling).strip().lower()
        if pooling_mode not in {"avg", "spatial"}:
            raise ValueError("encoder_pooling must be 'avg' or 'spatial'.")

        self.landmark_count = int(landmark_count)
        self.coordinate_dimensions = int(coordinate_dimensions)
        self.activation = str(activation).strip().lower()
        self.encoder_pooling = pooling_mode
        self.feature_dim = int(feature_dim)
        self.cnn_channels = channels

        blocks: list[nn.Module] = []
        in_channels = self.coordinate_dimensions
        for out_channels in channels:
            blocks.extend(
                [
                    nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1),
                    _activation_layer(self.activation),
                ]
            )
            in_channels = out_channels
        if pooling_mode == "avg":
            blocks.append(nn.AdaptiveAvgPool1d(1))
            blocks.append(nn.Flatten(start_dim=1))
            if channels[-1] != self.feature_dim:
                blocks.append(nn.Linear(channels[-1], self.feature_dim))
                blocks.append(_activation_layer(self.activation))
        else:
            blocks.append(nn.Flatten(start_dim=1))
            blocks.append(
                nn.Linear(channels[-1] * self.landmark_count, self.feature_dim)
            )
            blocks.append(_activation_layer(self.activation))
        self.features = nn.Sequential(*blocks)

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        if frames.ndim != 3:
            raise ValueError(
                f"CNN1DFrameEncoder expects [batch, {self.coordinate_dimensions}, "
                f"{self.landmark_count}]; received {tuple(frames.shape)}."
            )
        if frames.shape[0] == 0:
            raise ValueError("Frame batch must not be empty.")
        if frames.shape[1:] != (self.coordinate_dimensions, self.landmark_count):
            raise ValueError(
                f"Expected frame shape [batch, {self.coordinate_dimensions}, "
                f"{self.landmark_count}], received {tuple(frames.shape)}."
            )
        if not frames.is_floating_point():
            raise TypeError("Model inputs must use a floating-point tensor dtype.")
        return self.features(frames)


class CNN1DLSTMClassifier(nn.Module):
    """Classify temporal landmark sequences ``[B, T, C, 21]`` into class logits."""

    def __init__(
        self,
        num_classes: int,
        cnn_channels: Sequence[int] = (32,),
        feature_dim: int = 64,
        lstm_hidden_size: int = 128,
        lstm_num_layers: int = 1,
        lstm_dropout: float = 0.0,
        bidirectional: bool = False,
        embedding_dropout: float = 0.4,
        head_dropout: float = 0.4,
        sequence_length: int = 30,
        head_variant: str = "gap_bn_dropout",
        input_channels: int = 6,
        landmark_count: int = 21,
        hand_geometry: bool = True,
        geometry_dim: int = HAND_GEOMETRY_DIM,
        geometry_projection_dim: int | None = None,
        activation: str = "leaky_relu",
        encoder_pooling: str = "spatial",
        *,
        classifier_dropout: float | None = None,
    ) -> None:
        super().__init__()
        if classifier_dropout is not None:
            embedding_dropout = classifier_dropout
        if num_classes < 2:
            raise ValueError("num_classes must be at least 2.")
        if lstm_hidden_size <= 0 or lstm_num_layers <= 0 or sequence_length <= 0:
            raise ValueError("LSTM dimensions and sequence_length must be positive.")
        if (
            not 0.0 <= lstm_dropout < 1.0
            or not 0.0 <= embedding_dropout < 1.0
            or not 0.0 <= head_dropout < 1.0
        ):
            raise ValueError("Dropout values must be in [0, 1).")
        if head_variant not in {"baseline", "gap_bn_dropout"}:
            raise ValueError("head_variant must be 'baseline' or 'gap_bn_dropout'.")
        if hand_geometry and (int(landmark_count) != 21 or int(input_channels) < 3):
            raise ValueError(
                "hand_geometry requires 21 landmarks and at least 3 position input channels."
            )
        if hand_geometry and int(geometry_dim) != HAND_GEOMETRY_DIM:
            raise ValueError(f"geometry_dim must be {HAND_GEOMETRY_DIM}.")

        self.num_classes = int(num_classes)
        self.input_channels = int(input_channels)
        self.landmark_count = int(landmark_count)
        self.sequence_length = int(sequence_length)
        self.feature_dim = int(feature_dim)
        self.lstm_hidden_size = int(lstm_hidden_size)
        self.lstm_num_layers = int(lstm_num_layers)
        self.lstm_dropout = float(lstm_dropout)
        self.bidirectional = bool(bidirectional)
        self.embedding_dropout = float(embedding_dropout)
        self.head_dropout = float(head_dropout)
        self.cnn_channels = tuple(int(c) for c in cnn_channels)
        self.head_variant = head_variant
        self.hand_geometry = bool(hand_geometry)
        self.geometry_dim = HAND_GEOMETRY_DIM if self.hand_geometry else 0
        self.geometry_projection_dim = (
            None if geometry_projection_dim is None else int(geometry_projection_dim)
        )

        self.frame_encoder = CNN1DFrameEncoder(
            cnn_channels=self.cnn_channels,
            feature_dim=self.feature_dim,
            landmark_count=self.landmark_count,
            coordinate_dimensions=self.input_channels,
            activation=activation,
            encoder_pooling=encoder_pooling,
        )
        self.activation = self.frame_encoder.activation
        self.encoder_pooling = self.frame_encoder.encoder_pooling

        if self.hand_geometry:
            if self.geometry_projection_dim is not None:
                if self.geometry_projection_dim <= 0:
                    raise ValueError("geometry_projection_dim must be positive.")
                self.geometry_projection: nn.Module | None = nn.Sequential(
                    nn.Linear(self.geometry_dim, self.geometry_projection_dim),
                    _activation_layer(self.activation),
                )
                lstm_geo_dim = self.geometry_projection_dim
            else:
                self.geometry_projection = None
                lstm_geo_dim = self.geometry_dim
        else:
            self.geometry_projection = None
            lstm_geo_dim = 0

        self.embedding_drop = nn.Dropout(p=self.embedding_dropout)
        self.lstm_input_size = self.feature_dim + lstm_geo_dim
        self.lstm = nn.LSTM(
            input_size=self.lstm_input_size,
            hidden_size=self.lstm_hidden_size,
            num_layers=self.lstm_num_layers,
            batch_first=True,
            dropout=self.lstm_dropout if self.lstm_num_layers > 1 else 0.0,
            bidirectional=self.bidirectional,
        )
        directions = 2 if self.bidirectional else 1
        head_in = self.lstm_hidden_size * directions
        self.classifier = (
            nn.Sequential(
                nn.BatchNorm1d(head_in),
                nn.Dropout(p=self.head_dropout),
                nn.Linear(head_in, self.num_classes),
            )
            if head_variant == "gap_bn_dropout"
            else nn.Sequential(
                nn.Dropout(p=self.head_dropout),
                nn.Linear(head_in, self.num_classes),
            )
        )

    def encode_frames(
        self,
        inputs: torch.Tensor,
        lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        self._validate_inputs(inputs)
        batch_size, time_steps = inputs.shape[:2]
        frames = inputs.reshape(
            batch_size * time_steps, self.input_channels, self.landmark_count
        )
        embeddings = self.frame_encoder(frames).reshape(
            batch_size, time_steps, self.feature_dim
        )
        if self.hand_geometry:
            geometry = extract_hand_geometry(inputs[:, :, :3, :]).to(
                device=inputs.device, dtype=embeddings.dtype
            )
            if lengths is not None:
                valid_steps = (
                    torch.arange(time_steps, device=inputs.device)[None, :]
                    < lengths.to(inputs.device)[:, None]
                )
                geometry = geometry * valid_steps.unsqueeze(-1)
            if self.geometry_projection is not None:
                geometry = self.geometry_projection(
                    geometry.reshape(batch_size * time_steps, -1)
                ).reshape(batch_size, time_steps, -1)
            embeddings = torch.cat((embeddings, geometry), dim=-1)
        return self.embedding_drop(embeddings)

    def forward(
        self,
        inputs: torch.Tensor,
        lengths: torch.Tensor | Sequence[int] | None = None,
    ) -> torch.Tensor:
        valid_lengths = (
            self._validate_lengths(lengths, batch=inputs.shape[0], time=inputs.shape[1])
            if lengths is not None
            else None
        )
        batch_size = inputs.shape[0]
        features = self.encode_frames(inputs, lengths=valid_lengths)
        if valid_lengths is None:
            _, (hidden, _) = self.lstm(features)
        else:
            packed = nn.utils.rnn.pack_padded_sequence(
                features,
                valid_lengths.detach().to("cpu"),
                batch_first=True,
                enforce_sorted=False,
            )
            _, (hidden, _) = self.lstm(packed)

        directions = 2 if self.bidirectional else 1
        hidden = hidden.reshape(
            self.lstm_num_layers,
            directions,
            batch_size,
            self.lstm_hidden_size,
        )[-1]
        last_hidden = (
            torch.cat((hidden[0], hidden[1]), dim=1)
            if self.bidirectional
            else hidden[0]
        )

        if (
            self.head_variant == "gap_bn_dropout"
            and self.training
            and last_hidden.shape[0] == 1
        ):
            batch_norm = self.classifier[0]
            was_training = batch_norm.training
            try:
                batch_norm.eval()
                logits = self.classifier(last_hidden)
            finally:
                batch_norm.train(was_training)
        else:
            logits = self.classifier(last_hidden)
        if logits.shape != (batch_size, self.num_classes):
            raise RuntimeError("Classifier produced an unexpected logits shape.")
        return logits

    @staticmethod
    def _validate_lengths(
        lengths: torch.Tensor | Sequence[int], *, batch: int, time: int
    ) -> torch.Tensor:
        tensor = (
            lengths
            if torch.is_tensor(lengths)
            else torch.as_tensor(lengths, dtype=torch.long)
        )
        if tensor.ndim != 1 or int(tensor.shape[0]) != batch:
            raise ValueError(
                f"lengths must be 1-D with one value per sample ({batch}); "
                f"received shape {tuple(tensor.shape)}."
            )
        if tensor.is_floating_point() or tensor.dtype == torch.bool:
            raise TypeError("lengths must be an integer tensor.")
        if int(tensor.min().item()) < 1 or int(tensor.max().item()) > time:
            raise ValueError(
                "Every length must satisfy 1 <= length <= time_steps; received "
                f"[{int(tensor.min().item())}, {int(tensor.max().item())}] for time_steps={time}."
            )
        return tensor.to(dtype=torch.long)

    def _validate_inputs(self, inputs: torch.Tensor) -> None:
        if inputs.ndim != 4:
            raise ValueError(
                f"CNN1DLSTMClassifier expects [batch, time, {self.input_channels}, "
                f"{self.landmark_count}]; received {tuple(inputs.shape)}."
            )
        if inputs.shape[0] <= 0 or inputs.shape[1] <= 0:
            raise ValueError("Batch size and time_steps must be non-zero.")
        if inputs.shape[2:] != (self.input_channels, self.landmark_count):
            raise ValueError(
                f"Expected input shape [batch, time, {self.input_channels}, "
                f"{self.landmark_count}], received {tuple(inputs.shape)}."
            )
        if not inputs.is_floating_point():
            raise TypeError("Model inputs must use a floating-point tensor dtype.")
        if not torch.isfinite(inputs).all():
            raise ValueError("Model inputs contain NaN or infinite values.")
