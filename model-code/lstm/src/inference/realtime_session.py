"""Realtime gesture session consuming strictly raw landmarks."""

from __future__ import annotations

import time
from typing import Any, Mapping, Sequence

import numpy as np

from src.features.landmark_normalization import (
    landmarks_to_channels_first,
    normalize_landmarks,
)
from src.features.temporal_buffer import PredictionSmoother, TemporalWindowBuffer
from src.inference.predictor import GesturePredictor


class RealtimeGestureSession:
    def __init__(
        self,
        predictor: GesturePredictor,
        sequence_length: int,
        window_stride: int,
        prediction_smoothing_window: int,
        normalization: Mapping[str, Any],
        class_names: Sequence[str],
    ) -> None:
        if not class_names:
            raise ValueError("class_names must not be empty.")
        self.predictor = predictor
        self.class_names = [str(name) for name in class_names]
        self.normalization = dict(normalization)
        self.sequence_length = int(sequence_length)
        self.buffer = TemporalWindowBuffer(
            sequence_length=self.sequence_length, stride=int(window_stride)
        )
        self.smoother = PredictionSmoother(window_size=int(prediction_smoothing_window))

    @property
    def buffered_frames(self) -> int:
        return self.buffer.buffered_count

    def reset(self) -> None:
        self.buffer.reset()
        self.smoother.reset()

    def update(
        self,
        raw_landmarks: np.ndarray,
        image_width: int,
        image_height: int,
    ) -> dict[str, Any] | None:
        landmarks = np.asarray(raw_landmarks, dtype=np.float64)
        if landmarks.shape != (21, 3):
            raise ValueError(f"raw_landmarks must be [21, 3], got {landmarks.shape}.")
        if not np.isfinite(landmarks).all():
            raise ValueError("raw_landmarks contains NaN or infinite values.")
        if (
            isinstance(image_width, bool)
            or isinstance(image_height, bool)
            or int(image_width) <= 0
            or int(image_height) <= 0
        ):
            raise ValueError("image_width and image_height must be positive integers.")

        normalized = normalize_landmarks(
            landmarks,
            int(image_width),
            int(image_height),
            origin_index=self.normalization["origin_index"],
            scale_reference_index=self.normalization["scale_reference_index"],
            epsilon=self.normalization["epsilon"],
            aspect_correct_y=self.normalization["aspect_correct_y"],
        )
        window = self.buffer.push(landmarks_to_channels_first(normalized))
        if window is None:
            return None

        started = time.perf_counter()
        probabilities, label, confidence = self.predictor.predict(window)
        inference_ms = (time.perf_counter() - started) * 1000.0
        display_index, display_confidence = self.smoother.update(probabilities)
        return {
            "label": label,
            "confidence": float(confidence),
            "display_label": self.class_names[display_index],
            "display_confidence": float(display_confidence),
            "window_ready": True,
            "buffered_frames": self.buffer.buffered_count,
            "inference_ms": inference_ms,
        }
