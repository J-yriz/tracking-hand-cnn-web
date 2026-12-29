"""Window temporal streaming dan smoothing prediksi khusus tampilan.

``TemporalWindowBuffer`` mengumpulkan landmark ternormalisasi per frame dan
mengeluarkan window ``[T, 3, 21]`` bergeser setiap ``stride`` frame setelah
buffer penuh.

``PredictionSmoother`` merata-ratakan probabilitas class untuk label di layar.
Ini hanya alat tampilan: tidak pernah masuk ke model dan tidak masuk evaluasi.
"""

from __future__ import annotations

from collections import deque

import numpy as np

LANDMARK_COUNT = 21
COORDINATE_COUNT = 3


class TemporalWindowBuffer:
    """Buffer landmark panjang tetap yang mengeluarkan window setiap stride."""

    def __init__(self, sequence_length: int = 30, stride: int = 10) -> None:
        if isinstance(sequence_length, bool) or not isinstance(sequence_length, int):
            raise ValueError("sequence_length harus integer positif.")
        if isinstance(stride, bool) or not isinstance(stride, int):
            raise ValueError("stride harus integer positif.")
        if sequence_length <= 0 or stride <= 0:
            raise ValueError("sequence_length dan stride harus > 0.")
        self.sequence_length = sequence_length
        self.stride = stride
        self._frames: deque[np.ndarray] = deque(maxlen=sequence_length)
        self._frames_since_window = stride

    @property
    def buffered_count(self) -> int:
        return len(self._frames)

    def reset(self) -> None:
        """Kosongkan buffer (tidak ada tangan, seek, atau ganti sumber)."""
        self._frames.clear()
        self._frames_since_window = self.stride

    def push(self, frame_normalized_channels_first: np.ndarray) -> np.ndarray | None:
        """Tambah satu frame ``[3, 21]``; kembalikan window saat sudah waktunya."""
        frame = np.asarray(frame_normalized_channels_first, dtype=np.float32)
        if frame.shape != (COORDINATE_COUNT, LANDMARK_COUNT):
            raise ValueError(f"Butuh bentuk frame [3, 21], diterima {frame.shape}.")
        if not np.isfinite(frame).all():
            raise ValueError("Frame mengandung NaN atau nilai tak hingga.")

        self._frames.append(np.ascontiguousarray(frame))
        self._frames_since_window += 1
        if len(self._frames) < self.sequence_length:
            return None

        # Keluarkan window penuh pertama langsung, lalu sekali per stride.
        if self._frames_since_window >= self.stride:
            self._frames_since_window = 0
            return np.stack(tuple(self._frames), axis=0).astype(np.float32, copy=False)
        return None


class PredictionSmoother:
    """Rata-ratakan probabilitas class dari ``window_size`` prediksi terakhir."""

    def __init__(self, window_size: int = 1) -> None:
        if isinstance(window_size, bool) or not isinstance(window_size, int):
            raise ValueError("window_size harus integer positif.")
        if window_size <= 0:
            raise ValueError("window_size harus > 0.")
        self.window_size = window_size
        self._history: deque[np.ndarray] = deque(maxlen=window_size)

    def reset(self) -> None:
        self._history.clear()

    def update(self, probabilities: np.ndarray) -> tuple[int, float]:
        """Kembalikan ``(class_index, confidence)`` dari probabilitas rata-rata."""
        values = np.asarray(probabilities, dtype=np.float64)
        if values.ndim != 1 or values.size == 0:
            raise ValueError("probabilities harus array 1D yang tidak kosong.")
        if not np.isfinite(values).all():
            raise ValueError("probabilities mengandung NaN atau nilai tak hingga.")
        if values.min() < 0.0:
            raise ValueError("probabilities tidak boleh negatif.")

        self._history.append(values.copy())
        mean = np.mean(np.stack(tuple(self._history), axis=0), axis=0)
        index = int(np.argmax(mean))
        return index, float(mean[index])
