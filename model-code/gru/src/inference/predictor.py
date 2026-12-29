"""Muat checkpoint sequence dan jalankan pada satu window landmark.

Normalisasi adalah tugas pemanggil: window prediksi harus sudah dibangun dari
landmark mentah yang dinormalisasi relatif pergelangan, sama seperti data
training.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from src.models.cnn1d_gru import CNN1DGRUClassifier
from src.utils.checkpoint import load_checkpoint

REQUIRED_CHECKPOINT_KEYS = (
    "model_state_dict",
    "model_config",
    "class_to_idx",
    "normalization_metadata",
    "sequence_metadata",
    "num_classes",
)


def _validate_class_mapping(
    payload: Mapping[str, Any],
) -> tuple[list[str], dict[str, int]]:
    mapping = payload["class_to_idx"]
    if not isinstance(mapping, Mapping) or not mapping:
        raise ValueError("Checkpoint class_to_idx harus mapping tidak kosong.")
    class_to_idx = {str(name): int(index) for name, index in mapping.items()}
    indices = sorted(class_to_idx.values())
    if indices != list(range(len(indices))):
        raise ValueError("Indeks class_to_idx checkpoint harus berurutan mulai 0.")
    class_names = [
        name for name, _ in sorted(class_to_idx.items(), key=lambda item: item[1])
    ]
    return class_names, class_to_idx


def load_sequence_checkpoint(
    path: str | Path, device: torch.device | str = "cpu"
) -> dict[str, Any]:
    """Muat checkpoint model final dan bangun ulang classifier.

    Semua field normalisasi dan sequence wajib ada di checkpoint.
    Tidak ada fallback diam-diam ke pengaturan default.
    """
    checkpoint = load_checkpoint(path, map_location="cpu")
    missing = [key for key in REQUIRED_CHECKPOINT_KEYS if key not in checkpoint]
    if missing:
        raise ValueError(
            f"Checkpoint tidak punya metadata wajib: {missing}. "
            "Ekspor ulang dengan pipeline training saat ini."
        )

    architecture = str(checkpoint.get("architecture", "cnn1d_gru")).strip().lower()
    if architecture != "cnn1d_gru":
        raise ValueError(
            f"Arsitektur checkpoint tidak cocok: {architecture!r}; diharapkan 'cnn1d_gru'."
        )
    raw_model_config = checkpoint["model_config"]
    if not isinstance(raw_model_config, Mapping):
        raise ValueError("Checkpoint model_config harus mapping.")
    model_config = dict(raw_model_config)
    head_variant = str(
        model_config.get("head_variant", checkpoint.get("head_variant", "baseline"))
    )
    model_config.setdefault("head_variant", head_variant)
    num_classes = int(checkpoint["num_classes"])
    if num_classes < 2:
        raise ValueError("Checkpoint num_classes minimal 2.")

    normalization = checkpoint["normalization_metadata"]
    if not isinstance(normalization, Mapping):
        raise ValueError("Checkpoint normalization_metadata harus mapping.")
    sequence_metadata = checkpoint["sequence_metadata"]
    if not isinstance(sequence_metadata, Mapping):
        raise ValueError("Checkpoint sequence_metadata harus mapping.")
    sequence_length = int(sequence_metadata.get("sequence_length", 0))
    if sequence_length <= 0:
        raise ValueError(
            "Checkpoint sequence_metadata harus mendefinisikan sequence_length."
        )
    modality = str(sequence_metadata.get("modality", "position")).strip().lower()
    if modality not in {"position", "flow", "combined"}:
        raise ValueError(f"Checkpoint modality tidak didukung: {modality!r}.")
    expected_channels = 6 if modality == "combined" else 3
    actual_channels = int(model_config.get("input_channels", 3))
    if actual_channels != expected_channels:
        raise ValueError(
            f"Checkpoint input_channels={actual_channels} tidak cocok dengan "
            f"modality={modality!r} (butuh {expected_channels})."
        )
    selected_landmarks = sequence_metadata.get("selected_landmarks")

    class_names, class_to_idx = _validate_class_mapping(checkpoint)
    if len(class_names) != num_classes:
        raise ValueError(
            "Checkpoint num_classes tidak cocok dengan entri class_to_idx."
        )

    model = CNN1DGRUClassifier(num_classes=num_classes, **dict(model_config))
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    target = torch.device(device)
    model.to(target)
    model.eval()

    return {
        "architecture": architecture,
        "head_variant": head_variant,
        "model": model,
        "class_names": class_names,
        "class_to_idx": class_to_idx,
        "normalization": dict(normalization),
        "sequence_length": sequence_length,
        "modality": modality,
        "selected_landmarks": (
            [int(value) for value in selected_landmarks]
            if selected_landmarks is not None
            else None
        ),
        "wrist_trajectory": int(model_config.get("wrist_trajectory_dim", 0)) > 0,
        "checkpoint": checkpoint,
    }


def probabilities_to_label(
    probabilities: Sequence[float] | np.ndarray,
    class_names: Sequence[str],
) -> tuple[str, float]:
    """Kembalikan nama kelas dengan probabilitas tertinggi dan confidence-nya."""
    values = np.asarray(probabilities, dtype=np.float64)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("probabilities harus array 1D tidak kosong.")
    if len(class_names) != values.size:
        raise ValueError("Panjang class_names harus sama dengan vektor probabilitas.")
    if not np.isfinite(values).all():
        raise ValueError("probabilities berisi nilai NaN atau tak hingga.")
    index = int(np.argmax(values))
    return str(class_names[index]), float(values[index])


class SequencePredictor:
    """Jalankan satu window ternormalisasi ``[T, 3, 21]`` (atau 6ch) lewat classifier."""

    def __init__(
        self,
        model: nn.Module,
        class_names: Sequence[str],
        device: torch.device | str = "cpu",
        sequence_length: int | None = None,
        wrist_trajectory: bool = False,
        modality: str = "position",
        selected_landmarks: Sequence[int] | None = None,
    ) -> None:
        if not class_names:
            raise ValueError("class_names tidak boleh kosong.")
        modality_name = str(modality).strip().lower()
        if modality_name not in {"position", "flow", "combined"}:
            raise ValueError(f"modality tidak didukung: {modality!r}.")
        self.model = model
        self.class_names = [str(name) for name in class_names]
        self.device = torch.device(device)
        self.sequence_length = sequence_length
        self.wrist_trajectory = bool(wrist_trajectory)
        self.modality = modality_name
        self.expected_channels = 6 if modality_name == "combined" else 3
        if selected_landmarks is None:
            self.landmark_mask: np.ndarray | None = None
        else:
            mask = np.zeros(21, dtype=np.float32)
            mask[[int(index) for index in selected_landmarks]] = 1.0
            self.landmark_mask = None if mask.all() else mask.reshape(1, 1, 21)
        self.model.to(self.device)
        self.model.eval()

    def _prepare_window(self, values: np.ndarray) -> np.ndarray:
        if values.ndim != 3 or values.shape[2] != 21:
            raise ValueError(f"Window harus [T, 3, 21], diterima {values.shape}.")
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
                if self.modality == "flow":
                    prepared = flow
                else:
                    prepared = np.concatenate([positions, flow], axis=1)
        elif channels == self.expected_channels:
            prepared = values
        else:
            raise ValueError(
                f"Window harus [T, 3, 21] atau [T, {self.expected_channels}, 21], "
                f"diterima {values.shape}."
            )
        return np.ascontiguousarray(prepared, dtype=np.float32)

    def predict(
        self,
        window: np.ndarray,
        wrist: np.ndarray | None = None,
    ) -> tuple[np.ndarray, str, float]:
        """Kembalikan ``(probabilities, label, confidence)`` untuk satu window."""
        values = np.asarray(window, dtype=np.float32)
        if (
            values.ndim != 3
            or values.shape[2] != 21
            or values.shape[1] not in (3, self.expected_channels)
        ):
            raise ValueError(f"Window harus [T, 3, 21], diterima {values.shape}.")
        if values.shape[0] == 0:
            raise ValueError("Window prediksi harus berisi minimal satu frame.")
        if not np.isfinite(values).all():
            raise ValueError("Window prediksi mengandung NaN atau nilai tak hingga.")
        values = self._prepare_window(values)

        wrist_tensor = None
        if self.wrist_trajectory:
            if wrist is None:
                raise ValueError("Checkpoint ini butuh wrist trajectory.")
            wrist_values = np.asarray(wrist, dtype=np.float32)
            if wrist_values.shape != (values.shape[0], 3):
                raise ValueError(f"Wrist harus [T, 3], diterima {wrist_values.shape}.")
            if not np.isfinite(wrist_values).all():
                raise ValueError("Wrist trajectory berisi nilai NaN atau tak hingga.")
            wrist_tensor = torch.from_numpy(wrist_values).unsqueeze(0).to(self.device)
        elif wrist is not None:
            raise ValueError(
                "Wrist trajectory diberikan ke model yang tidak memakainya."
            )

        inputs = torch.from_numpy(values).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = (
                self.model(inputs, wrist_trajectory=wrist_tensor)
                if wrist_tensor is not None
                else self.model(inputs)
            )
            probabilities = torch.softmax(logits, dim=1)[0].cpu().numpy()
        label, confidence = probabilities_to_label(probabilities, self.class_names)
        return probabilities.astype(np.float64), label, confidence
