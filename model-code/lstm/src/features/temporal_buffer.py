"""Streaming temporal window buffer and display-only prediction smoother."""

from __future__ import annotations

from collections import deque

import numpy as np

LANDMARK_COUNT = 21
COORDINATE_COUNT = 3


class TemporalWindowBuffer:
    def __init__(self, sequence_length: int = 30, stride: int = 10) -> None:
        if isinstance(sequence_length, bool) or not isinstance(sequence_length, int):
            raise ValueError("sequence_length must be a positive integer.")
        if isinstance(stride, bool) or not isinstance(stride, int):
            raise ValueError("stride must be a positive integer.")
        if sequence_length <= 0 or stride <= 0:
            raise ValueError("sequence_length and stride must be > 0.")
        self.sequence_length = sequence_length
        self.stride = stride
        self._frames: deque[np.ndarray] = deque(maxlen=sequence_length)
        self._frames_since_window = stride

    @property
    def buffered_count(self) -> int:
        return len(self._frames)

    def reset(self) -> None:
        self._frames.clear()
        self._frames_since_window = self.stride

    def push(self, frame_normalized_channels_first: np.ndarray) -> np.ndarray | None:
        frame = np.asarray(frame_normalized_channels_first, dtype=np.float32)
        if frame.shape != (COORDINATE_COUNT, LANDMARK_COUNT):
            raise ValueError(f"Expected frame shape [3, 21], got {frame.shape}.")
        if not np.isfinite(frame).all():
            raise ValueError("Frame contains NaN or infinite values.")

        self._frames.append(np.ascontiguousarray(frame))
        self._frames_since_window += 1
        if len(self._frames) < self.sequence_length:
            return None
        if self._frames_since_window >= self.stride:
            self._frames_since_window = 0
            return np.stack(tuple(self._frames), axis=0).astype(np.float32, copy=False)
        return None


class PredictionSmoother:
    def __init__(self, window_size: int = 1) -> None:
        if isinstance(window_size, bool) or not isinstance(window_size, int):
            raise ValueError("window_size must be a positive integer.")
        if window_size <= 0:
            raise ValueError("window_size must be > 0.")
        self.window_size = window_size
        self._history: deque[np.ndarray] = deque(maxlen=window_size)

    def reset(self) -> None:
        self._history.clear()

    def update(self, probabilities: np.ndarray) -> tuple[int, float]:
        values = np.asarray(probabilities, dtype=np.float64)
        if values.ndim != 1 or values.size == 0:
            raise ValueError("probabilities must be a non-empty 1D array.")
        if not np.isfinite(values).all():
            raise ValueError("probabilities contains NaN or infinite values.")
        if values.min() < 0.0:
            raise ValueError("probabilities must not be negative.")

        self._history.append(values.copy())
        mean = np.mean(np.stack(tuple(self._history), axis=0), axis=0)
        index = int(np.argmax(mean))
        return index, float(mean[index])
