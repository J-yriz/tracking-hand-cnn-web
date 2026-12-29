"""Track tangan dengan identitas stabil.

MediaPipe mengembalikan 21 landmark per tangan dalam urutan bebas. Modul ini
mencocokkan deteksi ke track tetap dan menjaga voting handedness yang stabil
antar frame, jadi tangan kiri dan kanan tidak bertukar identitas di tengah video.

Modul ini tidak mengimpor MediaPipe, OpenCV, atau smoothing: perilaku
pencocokan yang sama dipakai extractor offline dan konsumen realtime.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

LANDMARK_COUNT = 21


@dataclass(frozen=True)
class TrackingConfig:
    """Pengaturan pencocokan identitas untuk ekstraksi dan konsumen realtime.

    Sengaja lokal di modul ini: pipeline ekstraksi tidak boleh mengimpor
    ``config.py`` root milik demo realtime. Default-nya sama dengan demo.
    """

    max_match_distance: float = 0.45
    handedness_penalty: float = 0.12
    track_timeout: float = 0.40
    handedness_vote_window: int = 9
    min_votes_for_handedness: int = 3


@dataclass(slots=True)
class Detection:
    """Satu tangan dari MediaPipe untuk satu frame."""

    landmarks: np.ndarray  # (21, 3) x, y, z ternormalisasi
    handedness: str
    score: float
    center: np.ndarray  # (2,) ternormalisasi
    bbox: tuple[float, float, float, float]  # x0, y0, x1, y1 ternormalisasi


@dataclass(slots=True)
class TrackedHand:
    """Deteksi yang terhubung ke track tetap."""

    track_id: int
    handedness: str
    score: float
    raw: np.ndarray
    center: np.ndarray
    bbox: tuple[float, float, float, float]
    age: float = 0.0


@dataclass
class TrackState:
    track_id: int
    handedness: str
    last_center: np.ndarray
    last_seen: float
    created_at: float
    votes: deque[str] = field(default_factory=deque)
    last_bbox: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)

    def stable_handedness(self, min_votes: int) -> str:
        if len(self.votes) < min_votes:
            return self.handedness
        counts: dict[str, int] = {}
        for label in self.votes:
            counts[label] = counts.get(label, 0) + 1
        return max(counts, key=counts.get)


def handedness_vote(landmarks: np.ndarray, label: str) -> str:
    """Percayai label MediaPipe; jika tidak ada, pakai heuristik posisi pergelangan."""
    if label in ("Left", "Right"):
        return label
    return "Left" if landmarks[0, 0] < 0.5 else "Right"


def build_detection(landmarks: np.ndarray, label: str, score: float) -> Detection:
    """Bungkus landmark satu tangan dengan centroid dan bounding box."""
    points = np.asarray(landmarks, dtype=np.float64)[:, :2]
    x0, y0 = points.min(axis=0)
    x1, y1 = points.max(axis=0)
    return Detection(
        landmarks=np.ascontiguousarray(landmarks, dtype=np.float64),
        handedness=handedness_vote(np.asarray(landmarks, dtype=np.float64), label),
        score=float(score),
        center=points.mean(axis=0),
        bbox=(float(x0), float(y0), float(x1), float(y1)),
    )


def match_detections(
    tracks: dict[int, TrackState],
    detections: list[Detection],
    max_distance: float,
    handedness_penalty: float,
) -> tuple[dict[int, int], list[int], list[int]]:
    """Cocokkan deteksi ke track dengan jarak pusat terdekat dan preferensi handedness.

    Mengembalikan ``(track_id -> indeks deteksi, track_id yang tidak cocok,
    indeks deteksi yang tidak cocok)``. Handedness hanya *preferensi*: jika
    MediaPipe membalik label untuk satu frame, posisi tetap menjaga identitas
    dan voting menyaring label tersebut.
    """
    candidates: list[tuple[float, float, int, int]] = []
    for track_id, track in tracks.items():
        for det_index, det in enumerate(detections):
            distance = float(np.linalg.norm(track.last_center - det.center))
            if distance > max_distance:
                continue
            cost = distance
            if det.handedness != track.handedness:
                cost += handedness_penalty
            candidates.append((cost, distance, track_id, det_index))

    candidates.sort(key=lambda item: (item[0], item[1]))
    assigned_tracks: dict[int, int] = {}
    used_detections: set[int] = set()
    for _cost, _distance, track_id, det_index in candidates:
        if track_id in assigned_tracks or det_index in used_detections:
            continue
        assigned_tracks[track_id] = det_index
        used_detections.add(det_index)

    unmatched_tracks = [tid for tid in tracks if tid not in assigned_tracks]
    unmatched_detections = [
        i for i in range(len(detections)) if i not in used_detections
    ]
    return assigned_tracks, unmatched_tracks, unmatched_detections


class HandTrackState:
    """Track tangan tetap untuk satu stream video.

    Panggil :meth:`update` sekali per frame dengan deteksi frame tersebut.
    Track bertahan saat deteksi hilang sebentar dan dihapus setelah
    ``track_timeout`` detik. Saat tangan kembali, id baru dibuat.
    """

    def __init__(self, tracking: TrackingConfig | None = None) -> None:
        self.tracking_config = tracking or TrackingConfig()
        self._tracks: dict[int, TrackState] = {}
        self._next_track_id = 1

    @property
    def tracks(self) -> dict[int, TrackState]:
        return self._tracks

    def reset(self) -> None:
        """Lupakan semua track (stream baru, seek, kamera restart)."""
        self._tracks.clear()

    def set_handedness(self, track_id: int, label: str) -> None:
        """Ganti label secara manual (dipakai tools dan test)."""
        track = self._tracks.get(track_id)
        if track is not None:
            track.handedness = label
            track.votes.clear()

    def update(self, detections: list[Detection], now: float) -> list[TrackedHand]:
        """Cocokkan deteksi ke track dan kembalikan tangan urut berdasarkan track id."""
        cfg = self.tracking_config
        # Track yang tidak terlihat lebih lama dari track_timeout dianggap hilang
        # permanen, meskipun deteksi berikutnya muncul dekat posisi terakhirnya.
        expired = [
            track_id
            for track_id, track in self._tracks.items()
            if now - track.last_seen > cfg.track_timeout
        ]
        for track_id in expired:
            del self._tracks[track_id]

        assignments, unmatched_tracks, unmatched_detections = match_detections(
            self._tracks,
            detections,
            cfg.max_match_distance,
            cfg.handedness_penalty,
        )

        for track_id in unmatched_tracks:
            track = self._tracks[track_id]
            if now - track.last_seen > cfg.track_timeout:
                del self._tracks[track_id]

        for track_id, det_index in assignments.items():
            track = self._tracks[track_id]
            det = detections[det_index]
            track.last_center = det.center
            track.last_bbox = det.bbox
            track.last_seen = now
            track.votes.append(det.handedness)
            track.handedness = track.stable_handedness(cfg.min_votes_for_handedness)

        for det_index in unmatched_detections:
            det = detections[det_index]
            track_id = self._next_track_id
            self._next_track_id += 1
            self._tracks[track_id] = TrackState(
                track_id=track_id,
                handedness=det.handedness,
                last_center=det.center,
                last_seen=now,
                created_at=now,
                votes=deque([det.handedness], maxlen=cfg.handedness_vote_window),
                last_bbox=det.bbox,
            )
            assignments[track_id] = det_index

        hands: list[TrackedHand] = []
        for track_id, det_index in assignments.items():
            det = detections[det_index]
            track = self._tracks[track_id]
            hands.append(
                TrackedHand(
                    track_id=track_id,
                    handedness=track.handedness,
                    score=det.score,
                    raw=det.landmarks,
                    center=det.center,
                    bbox=track.last_bbox,
                    age=now - track.created_at,
                )
            )
        hands.sort(key=lambda hand: hand.track_id)
        return hands
