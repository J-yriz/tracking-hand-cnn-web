"""Normalisasi per sampel untuk koordinat landmark tangan MediaPipe.

Setiap sampel dinormalisasi sendiri: tidak ada mean/std dataset yang dilatih,
jadi tidak ada statistik yang bocor antar split. Langkahnya:

1. Ubah ``y`` ke satuan lebar gambar (MediaPipe menormalisasi ``y`` dengan tinggi).
2. Kurangi landmark origin (pergelangan, indeks 0).
3. Bagi dengan jarak dari origin ke referensi skala (indeks 9, MCP jari tengah).

Hasilnya invarian terhadap translasi dan skala. Hasilnya **bukan** invarian
terhadap rotasi: orientasi adalah isyarat gestur yang penting.
"""

from __future__ import annotations

from collections.abc import Mapping
from math import isfinite
from typing import TypedDict

import numpy as np

LANDMARK_COUNT = 21
COORDINATE_COUNT = 3

METHOD = "wrist_relative_scaled"


class LandmarkNormalizationMetadata(TypedDict):
    """Deskripsi cara landmark dinormalisasi untuk checkpoint."""

    method: str
    origin_index: int
    scale_reference_index: int
    epsilon: float
    aspect_correct_y: bool
    scale_fallback: str
    rotation_invariant: bool
    z_handling: str


def normalize_landmarks(
    landmarks: np.ndarray,
    image_width: int,
    image_height: int,
    origin_index: int = 0,
    scale_reference_index: int = 9,
    epsilon: float = 1e-6,
    aspect_correct_y: bool = True,
) -> np.ndarray:
    """Kembalikan landmark ternormalisasi relatif pergelangan berbentuk ``[21, 3]``.

    ``landmarks`` adalah output MediaPipe ternormalisasi untuk satu tangan.
    ``image_width`` dan ``image_height`` adalah ukuran piksel frame asal
    landmark; nilainya dibutuhkan agar ``y`` sebanding dengan ``x`` dan ``z``.

    Landmark origin menjadi tepat ``[0, 0, 0]`` dan landmark referensi skala
    punya panjang satu, kecuali referensinya degenerat; saat itu landmark
    terjauh dari origin yang menentukan skala.
    """
    coordinates = np.asarray(landmarks, dtype=np.float64)
    if coordinates.shape != (LANDMARK_COUNT, COORDINATE_COUNT):
        raise ValueError(
            f"Butuh bentuk landmark [21, 3], diterima {coordinates.shape}."
        )
    if not np.isfinite(coordinates).all():
        raise ValueError("Landmark mengandung NaN atau nilai tak hingga.")
    if isinstance(image_width, bool) or isinstance(image_height, bool):
        raise ValueError("Lebar dan tinggi gambar harus angka positif.")
    if not isfinite(image_width) or not isfinite(image_height):
        raise ValueError("Lebar dan tinggi gambar harus finite.")
    if image_width <= 0 or image_height <= 0:
        raise ValueError("Lebar dan tinggi gambar harus positif.")
    if isinstance(origin_index, bool) or not isinstance(origin_index, int):
        raise ValueError("origin_index harus indeks landmark 0 sampai 20.")
    if isinstance(scale_reference_index, bool) or not isinstance(
        scale_reference_index, int
    ):
        raise ValueError("scale_reference_index harus indeks landmark 0 sampai 20.")
    if not 0 <= origin_index < LANDMARK_COUNT:
        raise ValueError("origin_index harus indeks landmark 0 sampai 20.")
    if not 0 <= scale_reference_index < LANDMARK_COUNT:
        raise ValueError("scale_reference_index harus indeks landmark 0 sampai 20.")
    if isinstance(epsilon, bool) or not isfinite(float(epsilon)) or epsilon <= 0:
        raise ValueError("epsilon harus finite dan positif.")

    transformed = coordinates.copy()
    if aspect_correct_y:
        transformed[:, 1] *= float(image_height) / float(image_width)
    centered = transformed - transformed[origin_index]

    scale = float(np.linalg.norm(centered[scale_reference_index]))
    if scale <= epsilon:
        # Referensi degenerat: pakai landmark terjauh dari origin.
        candidate_scales = np.linalg.norm(centered, axis=1)
        candidate_scales[origin_index] = 0.0
        scale = float(candidate_scales.max(initial=0.0))
    if not np.isfinite(scale) or scale <= epsilon:
        raise ValueError(
            "Tidak bisa menormalisasi landmark: semua titik tangan degenerat."
        )

    normalized = centered / scale
    if not np.isfinite(normalized).all():
        raise ValueError("Normalisasi landmark menghasilkan NaN atau tak hingga.")
    return normalized.astype(np.float32)


def landmarks_to_channels_first(landmarks: np.ndarray) -> np.ndarray:
    """Ubah ``[..., 21, 3]`` menjadi urutan channel CNN ``[..., 3, 21]``."""
    coordinates = np.asarray(landmarks)
    if coordinates.ndim < 2 or coordinates.shape[-2:] != (
        LANDMARK_COUNT,
        COORDINATE_COUNT,
    ):
        raise ValueError(
            f"Butuh landmark berakhiran [21, 3], diterima bentuk {coordinates.shape}."
        )
    if not np.isfinite(coordinates).all():
        raise ValueError("Landmark mengandung NaN atau nilai tak hingga.")
    return np.swapaxes(coordinates, -1, -2).astype(np.float32, copy=False)


def normalization_metadata(
    config: Mapping[str, object] | None = None,
) -> LandmarkNormalizationMetadata:
    """Validasi dan rapikan pengaturan normalisasi untuk checkpoint."""
    values = dict(config or {})
    method = values.get("method", METHOD)
    if method != METHOD:
        raise ValueError(f"Metode normalisasi landmark tidak didukung: {method!r}.")

    origin_value = values.get("origin_index", 0)
    reference_value = values.get("scale_reference_index", 9)
    epsilon_value = values.get("epsilon", 1e-6)
    aspect_value = values.get("aspect_correct_y", True)
    if isinstance(origin_value, bool) or not isinstance(origin_value, int):
        raise TypeError("origin_index normalisasi harus integer.")
    if isinstance(reference_value, bool) or not isinstance(reference_value, int):
        raise TypeError("scale_reference_index normalisasi harus integer.")
    if isinstance(epsilon_value, bool) or not isinstance(epsilon_value, (int, float)):
        raise TypeError("epsilon normalisasi harus angka.")
    if not isinstance(aspect_value, bool):
        raise TypeError("aspect_correct_y normalisasi harus boolean.")

    origin_index = origin_value
    scale_reference_index = reference_value
    epsilon = float(epsilon_value)
    if not 0 <= origin_index < LANDMARK_COUNT:
        raise ValueError("origin_index normalisasi harus 0 sampai 20.")
    if not 0 <= scale_reference_index < LANDMARK_COUNT:
        raise ValueError("scale_reference_index normalisasi harus 0 sampai 20.")
    if not isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon normalisasi harus finite dan positif.")
    return {
        "method": METHOD,
        "origin_index": origin_index,
        "scale_reference_index": scale_reference_index,
        "epsilon": epsilon,
        "aspect_correct_y": aspect_value,
        "scale_fallback": "farthest_landmark_from_origin",
        "rotation_invariant": False,
        "z_handling": "subtract_wrist_and_divide_by_same_hand_scale",
    }
