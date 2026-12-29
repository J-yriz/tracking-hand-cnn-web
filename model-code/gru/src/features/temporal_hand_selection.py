"""Pilih tepat satu tangan per frame, dengan kesinambungan sepanjang video.

Satu sampel gestur adalah satu tangan. Modul ini memilih tangan mana yang
dipakai. Kebijakan:

``tracked``  tangan terbesar di frame pertama, lalu tangan yang centroid-nya
             paling dekat dengan pilihan sebelumnya. Handedness hanya memecah
             seri, jadi label yang berubah satu frame tidak menukar tangan.
``largest``  bounding box terbesar di ruang gambar, setiap frame.
``first``    deteksi pertama MediaPipe, setiap frame.
``left`` / ``right``  berdasarkan handedness MediaPipe; ``None`` jika tidak ada.
``index``    indeks deteksi tetap (``hand_index``).
``reject``   hanya nol atau satu tangan yang diterima.
"""

from __future__ import annotations

import numpy as np

from src.features.hand_landmarks import (
    HandSelection,
    ImageLandmarkResult,
    MultipleHandsDetectedError,
)

POLICIES: tuple[str, ...] = (
    "tracked",
    "largest",
    "first",
    "left",
    "right",
    "index",
    "reject",
)


def _bbox_area(hand: np.ndarray, image_width: int, image_height: int) -> float:
    """Luas bounding box dalam satuan piksel."""
    width = float(np.ptp(hand[:, 0])) * float(image_width)
    height = float(np.ptp(hand[:, 1])) * float(image_height)
    return width * height


def _selection(detection: ImageLandmarkResult, index: int) -> HandSelection:
    return HandSelection(
        index=index,
        landmarks=detection.hands[index],
        handedness=detection.handedness[index],
        confidence=detection.confidence[index],
    )


def select_hand(
    detection: ImageLandmarkResult,
    policy: str = "largest",
    hand_index: int = 0,
) -> HandSelection | None:
    """Pilih satu tangan dari satu frame sesuai ``policy``."""
    if policy not in POLICIES:
        raise ValueError(
            f"hand_selection harus salah satu dari: {', '.join(POLICIES)}."
        )
    count = len(detection.hands)
    if count == 0:
        return None

    if policy == "reject":
        if count > 1:
            raise MultipleHandsDetectedError(
                f"Butuh paling banyak satu tangan, tetapi MediaPipe mendeteksi {count}."
            )
        return _selection(detection, 0)
    if policy == "first":
        return _selection(detection, 0)
    if policy == "index":
        if not 0 <= hand_index < count:
            return None
        return _selection(detection, hand_index)
    if policy in {"left", "right"}:
        for index, handedness in enumerate(detection.handedness):
            if handedness.casefold() == policy:
                return _selection(detection, index)
        return None

    # largest, dan frame pertama tracked
    areas = [
        _bbox_area(hand, detection.image_width, detection.image_height)
        for hand in detection.hands
    ]
    return _selection(detection, int(np.argmax(areas)))


class TemporalHandSelector:
    """Pilih satu tangan per frame dan pertahankan tangan yang sama antar frame."""

    def __init__(self, policy: str = "tracked", hand_index: int = 0) -> None:
        if policy not in POLICIES:
            raise ValueError(
                f"hand_selection harus salah satu dari: {', '.join(POLICIES)}."
            )
        if isinstance(hand_index, bool) or not isinstance(hand_index, int):
            raise ValueError("hand_index harus integer.")
        self.policy = policy
        self.hand_index = hand_index
        self._previous_centroid: np.ndarray | None = None
        self._previous_handedness: str | None = None

    def reset(self) -> None:
        """Lupakan pilihan sebelumnya (video baru atau jeda)."""
        self._previous_centroid = None
        self._previous_handedness = None

    def select(self, detection: ImageLandmarkResult) -> HandSelection | None:
        """Kembalikan tangan terpilih, atau ``None`` jika tidak ada yang bisa dipakai."""
        if not detection.hands:
            self.reset()
            return None

        if self.policy != "tracked" or self._previous_centroid is None:
            selected = select_hand(detection, self.policy, self.hand_index)
        else:
            selected = self._select_nearest(detection)

        if selected is None:
            self.reset()
            return None

        self._previous_centroid = selected.landmarks.mean(axis=0).astype(
            np.float32, copy=True
        )
        handedness = selected.handedness.casefold()
        if handedness in {"left", "right"}:
            self._previous_handedness = handedness
        return selected

    def _select_nearest(self, detection: ImageLandmarkResult) -> HandSelection:
        """Centroid terdekat ke pilihan sebelumnya; handedness memecah seri."""
        previous_handedness = (self._previous_handedness or "").casefold()
        index = min(
            range(len(detection.hands)),
            key=lambda candidate: (
                float(
                    np.linalg.norm(
                        detection.hands[candidate].mean(axis=0)
                        - self._previous_centroid
                    )
                ),
                detection.handedness[candidate].casefold() != previous_handedness,
            ),
        )
        return _selection(detection, index)
