"""Per-sample wrist-relative scaled normalization for MediaPipe 21 landmarks."""

from __future__ import annotations

from collections.abc import Mapping
from math import isfinite
from typing import TypedDict

import numpy as np

LANDMARK_COUNT = 21
COORDINATE_COUNT = 3
METHOD = "wrist_relative_scaled"


class LandmarkNormalizationMetadata(TypedDict):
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
    coordinates = np.asarray(landmarks, dtype=np.float64)
    if coordinates.shape != (LANDMARK_COUNT, COORDINATE_COUNT):
        raise ValueError(f"Expected landmark shape [21, 3], got {coordinates.shape}.")
    if not np.isfinite(coordinates).all():
        raise ValueError("Landmarks contain NaN or infinite values.")
    if isinstance(image_width, bool) or isinstance(image_height, bool):
        raise ValueError("image_width and image_height must be positive numbers.")
    if not isfinite(image_width) or not isfinite(image_height):
        raise ValueError("image_width and image_height must be finite.")
    if image_width <= 0 or image_height <= 0:
        raise ValueError("image_width and image_height must be positive.")
    if isinstance(origin_index, bool) or not isinstance(origin_index, int):
        raise ValueError("origin_index must be an integer in 0..20.")
    if isinstance(scale_reference_index, bool) or not isinstance(
        scale_reference_index, int
    ):
        raise ValueError("scale_reference_index must be an integer in 0..20.")
    if not 0 <= origin_index < LANDMARK_COUNT:
        raise ValueError("origin_index must be in 0..20.")
    if not 0 <= scale_reference_index < LANDMARK_COUNT:
        raise ValueError("scale_reference_index must be in 0..20.")
    if isinstance(epsilon, bool) or not isfinite(float(epsilon)) or epsilon <= 0:
        raise ValueError("epsilon must be finite and positive.")

    transformed = coordinates.copy()
    if aspect_correct_y:
        transformed[:, 1] *= float(image_height) / float(image_width)
    centered = transformed - transformed[origin_index]

    scale = float(np.linalg.norm(centered[scale_reference_index]))
    if scale <= epsilon:
        candidate_scales = np.linalg.norm(centered, axis=1)
        candidate_scales[origin_index] = 0.0
        scale = float(candidate_scales.max(initial=0.0))
    if not np.isfinite(scale) or scale <= epsilon:
        raise ValueError("Cannot normalize landmarks: all hand points are degenerate.")

    normalized = centered / scale
    if not np.isfinite(normalized).all():
        raise ValueError("Landmark normalization produced NaN or infinite values.")
    return normalized.astype(np.float32)


def landmarks_to_channels_first(landmarks: np.ndarray) -> np.ndarray:
    coordinates = np.asarray(landmarks)
    if coordinates.ndim < 2 or coordinates.shape[-2:] != (
        LANDMARK_COUNT,
        COORDINATE_COUNT,
    ):
        raise ValueError(
            f"Expected landmarks ending in [21, 3], got {coordinates.shape}."
        )
    if not np.isfinite(coordinates).all():
        raise ValueError("Landmarks contain NaN or infinite values.")
    return np.swapaxes(coordinates, -1, -2).astype(np.float32, copy=False)


def normalization_metadata(
    config: Mapping[str, object] | None = None,
) -> LandmarkNormalizationMetadata:
    values = dict(config or {})
    method = values.get("method", METHOD)
    if method != METHOD:
        raise ValueError(f"Unsupported landmark normalization method: {method!r}.")

    origin_value = values.get("origin_index", 0)
    reference_value = values.get("scale_reference_index", 9)
    epsilon_value = values.get("epsilon", 1e-6)
    aspect_value = values.get("aspect_correct_y", True)
    if isinstance(origin_value, bool) or not isinstance(origin_value, int):
        raise TypeError("normalization.origin_index must be an integer.")
    if isinstance(reference_value, bool) or not isinstance(reference_value, int):
        raise TypeError("normalization.scale_reference_index must be an integer.")
    if isinstance(epsilon_value, bool) or not isinstance(epsilon_value, (int, float)):
        raise TypeError("normalization.epsilon must be a number.")
    if not isinstance(aspect_value, bool):
        raise TypeError("normalization.aspect_correct_y must be a boolean.")

    epsilon = float(epsilon_value)
    if not 0 <= origin_value < LANDMARK_COUNT:
        raise ValueError("normalization.origin_index must be in 0..20.")
    if not 0 <= reference_value < LANDMARK_COUNT:
        raise ValueError("normalization.scale_reference_index must be in 0..20.")
    if not isfinite(epsilon) or epsilon <= 0:
        raise ValueError("normalization.epsilon must be finite and positive.")
    return {
        "method": METHOD,
        "origin_index": origin_value,
        "scale_reference_index": reference_value,
        "epsilon": epsilon,
        "aspect_correct_y": aspect_value,
        "scale_fallback": "farthest_landmark_from_origin",
        "rotation_invariant": False,
        "z_handling": "subtract_wrist_and_divide_by_same_hand_scale",
    }
