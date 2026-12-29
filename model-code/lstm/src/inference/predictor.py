"""Load validated CNN1D-LSTM checkpoints and predict gesture sequences."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from src.features.hand_geometry import HAND_GEOMETRY_DIM
from src.models.cnn1d_lstm import CNN1DLSTMClassifier
from src.utils.checkpoint import load_checkpoint

EXPECTED_ARCHITECTURE = "cnn1d_lstm"

REQUIRED_CHECKPOINT_KEYS = (
    "architecture",
    "model_state_dict",
    "model_config",
    "encoder_pooling",
    "activation",
    "geometry",
    "normalization",
    "landmark_selection",
    "ema",
    "artifact_hashes",
    "class_to_idx",
    "sequence_metadata",
    "num_classes",
)


def _validate_class_mapping(
    payload: Mapping[str, Any],
) -> tuple[list[str], dict[str, int]]:
    mapping = payload["class_to_idx"]
    if not isinstance(mapping, Mapping) or not mapping:
        raise ValueError("Checkpoint class_to_idx must be a non-empty mapping.")
    class_to_idx = {str(name): int(index) for name, index in mapping.items()}
    indices = sorted(class_to_idx.values())
    if indices != list(range(len(indices))):
        raise ValueError("Checkpoint class_to_idx indices must be contiguous from 0.")
    class_names = [
        name for name, _ in sorted(class_to_idx.items(), key=lambda item: item[1])
    ]
    return class_names, class_to_idx


def _validate_geometry(
    geometry: Any, model_config: Mapping[str, Any]
) -> dict[str, Any]:
    if not isinstance(geometry, Mapping):
        raise ValueError("Checkpoint 'geometry' must be a mapping.")
    enabled = bool(geometry.get("enabled", False))
    dim = int(geometry.get("dim", 0))
    if enabled and dim != HAND_GEOMETRY_DIM:
        raise ValueError(
            f"Checkpoint geometry.dim={dim} does not match expected {HAND_GEOMETRY_DIM}."
        )
    if bool(model_config.get("hand_geometry", enabled)) != enabled:
        raise ValueError(
            "Checkpoint geometry.enabled disagrees with model_config.hand_geometry."
        )
    return {
        "enabled": enabled,
        "dim": dim,
        "projection_dim": geometry.get("projection_dim"),
    }


def _validate_ema(ema: Any) -> dict[str, Any]:
    if not isinstance(ema, Mapping) or "enabled" not in ema:
        raise ValueError("Checkpoint 'ema' must be a mapping with 'enabled'.")
    return {
        "enabled": bool(ema["enabled"]),
        "decay": float(ema.get("decay", 0.999)),
        "warmup_steps": int(ema.get("warmup_steps", 100)),
    }


def load_sequence_checkpoint(
    path: str | Path, device: torch.device | str = "cpu"
) -> dict[str, Any]:
    """Load and validate a CNN1D-LSTM checkpoint and rebuild the classifier."""
    checkpoint = load_checkpoint(path, map_location="cpu")
    missing = [key for key in REQUIRED_CHECKPOINT_KEYS if key not in checkpoint]
    if missing:
        raise ValueError(
            f"Checkpoint is missing required metadata: {missing}. "
            "Re-export using the current CNN1D-LSTM training pipeline."
        )

    architecture = str(checkpoint["architecture"]).strip().lower()
    if architecture != EXPECTED_ARCHITECTURE:
        raise ValueError(
            f"Unsupported checkpoint architecture {architecture!r}; expected {EXPECTED_ARCHITECTURE!r}."
        )

    model_config = checkpoint["model_config"]
    if not isinstance(model_config, Mapping):
        raise ValueError("Checkpoint model_config must be a mapping.")
    num_classes = int(checkpoint["num_classes"])
    if num_classes < 2:
        raise ValueError("Checkpoint num_classes must be >= 2.")

    encoder_pooling = str(checkpoint["encoder_pooling"]).strip().lower()
    if (
        encoder_pooling
        != str(model_config.get("encoder_pooling", encoder_pooling)).strip().lower()
    ):
        raise ValueError("Checkpoint encoder_pooling disagrees with model_config.")
    activation = str(checkpoint["activation"]).strip().lower()
    if activation != str(model_config.get("activation", activation)).strip().lower():
        raise ValueError("Checkpoint activation disagrees with model_config.")
    geometry = _validate_geometry(checkpoint["geometry"], model_config)
    ema = _validate_ema(checkpoint["ema"])

    normalization = checkpoint.get("normalization") or checkpoint.get(
        "normalization_metadata"
    )
    if not isinstance(normalization, Mapping):
        raise ValueError("Checkpoint normalization metadata must be a mapping.")
    landmark_selection = checkpoint["landmark_selection"]
    if not isinstance(landmark_selection, Mapping):
        raise ValueError("Checkpoint landmark_selection must be a mapping.")
    artifact_hashes = checkpoint["artifact_hashes"]
    if not isinstance(artifact_hashes, Mapping):
        raise ValueError("Checkpoint artifact_hashes must be a mapping.")

    sequence_metadata = checkpoint["sequence_metadata"]
    if not isinstance(sequence_metadata, Mapping):
        raise ValueError("Checkpoint sequence_metadata must be a mapping.")
    sequence_length = int(sequence_metadata.get("sequence_length", 0))
    if sequence_length <= 0:
        raise ValueError(
            "Checkpoint sequence_metadata must define positive sequence_length."
        )
    modality = str(sequence_metadata.get("modality", "combined")).strip().lower()
    if modality not in {"position", "flow", "combined"}:
        raise ValueError(f"Unsupported checkpoint modality: {modality!r}.")
    expected_channels = 6 if modality == "combined" else 3
    actual_channels = int(model_config.get("input_channels", 6))
    if actual_channels != expected_channels:
        raise ValueError(
            f"Checkpoint input_channels={actual_channels} disagrees with modality={modality!r}."
        )

    selected_landmarks = landmark_selection.get("selected_landmarks")
    if selected_landmarks is None:
        selected_landmarks = sequence_metadata.get("selected_landmarks")

    class_names, class_to_idx = _validate_class_mapping(checkpoint)
    if len(class_names) != num_classes:
        raise ValueError("Checkpoint num_classes disagrees with class_to_idx.")

    model = CNN1DLSTMClassifier(num_classes=num_classes, **dict(model_config))
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    target = torch.device(device)
    model.to(target)
    model.eval()

    return {
        "architecture": architecture,
        "model": model,
        "model_config": dict(model_config),
        "encoder_pooling": encoder_pooling,
        "activation": activation,
        "geometry": geometry,
        "ema": ema,
        "artifact_hashes": dict(artifact_hashes),
        "class_names": class_names,
        "class_to_idx": class_to_idx,
        "normalization": dict(normalization),
        "landmark_selection": dict(landmark_selection),
        "sequence_length": sequence_length,
        "modality": modality,
        "selected_landmarks": (
            [int(value) for value in selected_landmarks]
            if selected_landmarks is not None
            else None
        ),
        "checkpoint": checkpoint,
    }


def probabilities_to_label(
    probabilities: Sequence[float] | np.ndarray,
    class_names: Sequence[str],
) -> tuple[str, float]:
    values = np.asarray(probabilities, dtype=np.float64)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("probabilities must be a non-empty 1D array.")
    if len(class_names) != values.size:
        raise ValueError("class_names length must match probabilities length.")
    if not np.isfinite(values).all():
        raise ValueError("probabilities contains NaN or infinite values.")
    index = int(np.argmax(values))
    return str(class_names[index]), float(values[index])


class GesturePredictor:
    """Run one normalized sequence window ``[T, 3, 21]`` (or ``[T, 6, 21]``) through CNN1D-LSTM."""

    def __init__(
        self,
        model: nn.Module,
        class_names: Sequence[str],
        device: torch.device | str = "cpu",
        sequence_length: int | None = None,
        modality: str = "combined",
        selected_landmarks: Sequence[int] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        if not class_names:
            raise ValueError("class_names must not be empty.")
        modality_name = str(modality).strip().lower()
        if modality_name not in {"position", "flow", "combined"}:
            raise ValueError(f"Unsupported modality: {modality!r}.")
        self.model = model
        self.class_names = [str(name) for name in class_names]
        self.device = torch.device(device)
        self.sequence_length = sequence_length
        self.modality = modality_name
        self.expected_channels = 6 if modality_name == "combined" else 3
        self.metadata = dict(metadata or {})
        if selected_landmarks is None:
            self.landmark_mask: np.ndarray | None = None
        else:
            mask = np.zeros(21, dtype=np.float32)
            mask[[int(index) for index in selected_landmarks]] = 1.0
            self.landmark_mask = None if mask.all() else mask.reshape(1, 1, 21)
        self.model.to(self.device)
        self.model.eval()

    @classmethod
    def from_checkpoint(
        cls, path: str | Path, device: torch.device | str = "cpu"
    ) -> "GesturePredictor":
        loaded = load_sequence_checkpoint(path, device=device)
        return cls(
            model=loaded["model"],
            class_names=loaded["class_names"],
            device=device,
            sequence_length=loaded["sequence_length"],
            modality=loaded["modality"],
            selected_landmarks=loaded["selected_landmarks"],
            metadata={
                "architecture": loaded["architecture"],
                "encoder_pooling": loaded["encoder_pooling"],
                "activation": loaded["activation"],
                "geometry": loaded["geometry"],
                "normalization": loaded["normalization"],
                "landmark_selection": loaded["landmark_selection"],
                "ema": loaded["ema"],
                "artifact_hashes": loaded["artifact_hashes"],
            },
        )

    def _prepare_window(self, values: np.ndarray) -> np.ndarray:
        if values.ndim != 3 or values.shape[2] != 21:
            raise ValueError(f"Window must be [T, C, 21], received {values.shape}.")
        channels = values.shape[1]
        if channels == self.expected_channels and self.modality == "position":
            prepared = values
        elif channels == 3:
            positions = values
            if self.landmark_mask is not None:
                positions = positions * self.landmark_mask
            if self.modality == "position":
                prepared = positions
            else:
                flow = np.diff(positions, axis=0, prepend=positions[:1])
                prepared = (
                    flow
                    if self.modality == "flow"
                    else np.concatenate([positions, flow], axis=1)
                )
        elif channels == self.expected_channels:
            prepared = values
        else:
            raise ValueError(
                f"Window must be [T, 3, 21] or [T, {self.expected_channels}, 21], "
                f"received {values.shape}."
            )
        return np.ascontiguousarray(prepared, dtype=np.float32)

    def predict(self, window: np.ndarray) -> tuple[np.ndarray, str, float]:
        values = np.asarray(window, dtype=np.float32)
        if (
            values.ndim != 3
            or values.shape[2] != 21
            or values.shape[1] not in (3, self.expected_channels)
        ):
            raise ValueError(
                f"Window must be [T, 3, 21] or [T, {self.expected_channels}, 21], got {values.shape}."
            )
        if values.shape[0] == 0:
            raise ValueError("Prediction window must contain at least one frame.")
        if not np.isfinite(values).all():
            raise ValueError("Prediction window contains NaN or infinite values.")
        values = self._prepare_window(values)
        inputs = torch.from_numpy(values).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self.model(inputs)
            probabilities = torch.softmax(logits, dim=1)[0].cpu().numpy()
        label, confidence = probabilities_to_label(probabilities, self.class_names)
        return probabilities.astype(np.float64), label, confidence


SequencePredictor = GesturePredictor
