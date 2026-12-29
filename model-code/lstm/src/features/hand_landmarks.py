"""MediaPipe Tasks Hand Landmarker wrapper returning strictly raw landmarks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from src.features.hand_tracking_state import HandTrackState, build_detection

LANDMARK_COUNT = 21
COORDINATE_COUNT = 3


@dataclass(frozen=True)
class ImageLandmarkResult:
    image_width: int
    image_height: int
    hands: tuple[np.ndarray, ...]
    handedness: tuple[str, ...]
    confidence: tuple[float, ...]
    track_ids: tuple[int, ...] = ()


@dataclass(frozen=True)
class HandSelection:
    index: int
    landmarks: np.ndarray
    handedness: str
    confidence: float


class MultipleHandsDetectedError(ValueError):
    """Raised when multi-hand frames are rejected under policy 'reject'."""


def _parse_handedness(result: Any) -> Any:
    return (
        getattr(result, "handednesses", None)
        or getattr(result, "handedness", None)
        or []
    )


def parse_hand_landmarker_result(
    result: Any,
    image_width: int,
    image_height: int,
) -> ImageLandmarkResult:
    if image_width <= 0 or image_height <= 0:
        raise ValueError("image_width and image_height must be positive.")

    raw_hands = getattr(result, "hand_landmarks", None) or []
    raw_handedness = _parse_handedness(result)
    hands: list[np.ndarray] = []
    handedness: list[str] = []
    confidences: list[float] = []

    for index, raw_hand in enumerate(raw_hands):
        coordinates = np.asarray(
            [[point.x, point.y, point.z] for point in raw_hand], dtype=np.float32
        )
        if coordinates.shape != (LANDMARK_COUNT, COORDINATE_COUNT):
            raise ValueError(
                f"MediaPipe hand {index} must have 21 xyz landmarks; got {coordinates.shape}."
            )
        if not np.isfinite(coordinates).all():
            raise ValueError(f"MediaPipe hand {index} contains NaN or infinite values.")
        hands.append(coordinates)

        categories = raw_handedness[index] if index < len(raw_handedness) else []
        category = categories[0] if categories else None
        handedness.append(str(getattr(category, "category_name", "Unknown")))
        raw_score = getattr(category, "score", None)
        confidences.append(float(raw_score) if raw_score is not None else 0.0)

    return ImageLandmarkResult(
        image_width=int(image_width),
        image_height=int(image_height),
        hands=tuple(hands),
        handedness=tuple(handedness),
        confidence=tuple(confidences),
    )


class HandLandmarkExtractor:
    """Own one MediaPipe Tasks HandLandmarker and extract raw 21-point landmarks."""

    def __init__(
        self,
        model_asset_path: str | Path,
        max_num_hands: int = 2,
        min_hand_detection_confidence: float = 0.5,
        min_hand_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        running_mode: Literal["IMAGE", "VIDEO"] = "VIDEO",
        tracking: Any | None = None,
        mediapipe_module: Any | None = None,
        cv2_module: Any | None = None,
    ) -> None:
        if running_mode not in {"IMAGE", "VIDEO"}:
            raise ValueError("running_mode must be 'IMAGE' or 'VIDEO'.")
        if isinstance(max_num_hands, bool) or not 1 <= int(max_num_hands) <= 2:
            raise ValueError("max_num_hands must be 1 or 2.")
        for name, value in (
            ("min_hand_detection_confidence", min_hand_detection_confidence),
            ("min_hand_presence_confidence", min_hand_presence_confidence),
            ("min_tracking_confidence", min_tracking_confidence),
        ):
            if not 0.0 <= float(value) <= 1.0:
                raise ValueError(f"{name} must be in [0, 1].")

        model_path = Path(model_asset_path)
        if not model_path.is_file():
            raise FileNotFoundError(f"MediaPipe task model not found: {model_path}")

        if mediapipe_module is None:
            import mediapipe as mediapipe_module
        if cv2_module is None:
            import cv2 as cv2_module

        self._mp = mediapipe_module
        self._cv2 = cv2_module
        self._model_path = model_path
        self._running_mode = running_mode
        self._last_timestamp_ms: int | None = None
        self._state = HandTrackState(tracking) if running_mode == "VIDEO" else None
        self._landmarker = self._create_landmarker(
            max_num_hands,
            min_hand_detection_confidence,
            min_hand_presence_confidence,
            min_tracking_confidence,
        )

    def _create_landmarker(
        self,
        max_num_hands: int,
        min_hand_detection_confidence: float,
        min_hand_presence_confidence: float,
        min_tracking_confidence: float,
    ) -> Any:
        try:
            vision = self._mp.tasks.vision
            options = vision.HandLandmarkerOptions(
                base_options=self._mp.tasks.BaseOptions(
                    model_asset_path=str(self._model_path)
                ),
                running_mode=getattr(vision.RunningMode, self._running_mode),
                num_hands=int(max_num_hands),
                min_hand_detection_confidence=float(min_hand_detection_confidence),
                min_hand_presence_confidence=float(min_hand_presence_confidence),
                min_tracking_confidence=float(min_tracking_confidence),
            )
            return vision.HandLandmarker.create_from_options(options)
        except AttributeError as exc:
            raise RuntimeError(
                "Installed MediaPipe package does not provide Tasks HandLandmarker API."
            ) from exc

    @property
    def running_mode(self) -> str:
        return self._running_mode

    def detect_bgr(
        self,
        image_bgr: np.ndarray,
        timestamp_ms: int | None = None,
    ) -> ImageLandmarkResult:
        if not isinstance(image_bgr, np.ndarray) or image_bgr.ndim != 3:
            raise ValueError("Expected HxWx3 OpenCV BGR uint8 image.")
        if image_bgr.shape[2] != 3 or 0 in image_bgr.shape[:2]:
            raise ValueError("Expected non-empty HxWx3 OpenCV BGR image.")
        if image_bgr.dtype != np.uint8:
            raise ValueError("OpenCV input image must have uint8 pixel dtype.")

        rgb = np.ascontiguousarray(
            self._cv2.cvtColor(image_bgr, self._cv2.COLOR_BGR2RGB)
        )
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)

        if self._running_mode == "IMAGE":
            if timestamp_ms is not None:
                raise ValueError("timestamp_ms is only used when running_mode='VIDEO'.")
            result = self._landmarker.detect(mp_image)
        else:
            if isinstance(timestamp_ms, bool) or not isinstance(timestamp_ms, int):
                raise ValueError("VIDEO mode requires an integer timestamp_ms.")
            if timestamp_ms < 0:
                raise ValueError("timestamp_ms must be non-negative.")
            if (
                self._last_timestamp_ms is not None
                and timestamp_ms <= self._last_timestamp_ms
            ):
                raise ValueError("VIDEO timestamps must strictly increase per frame.")
            result = self._landmarker.detect_for_video(mp_image, timestamp_ms)
            self._last_timestamp_ms = timestamp_ms

        height, width = image_bgr.shape[:2]
        parsed = parse_hand_landmarker_result(result, int(width), int(height))
        if self._running_mode == "VIDEO":
            return self._apply_tracking(parsed, timestamp_ms)
        return parsed

    def _apply_tracking(
        self, parsed: ImageLandmarkResult, timestamp_ms: int
    ) -> ImageLandmarkResult:
        assert self._state is not None
        detections = [
            build_detection(hand, parsed.handedness[index], parsed.confidence[index])
            for index, hand in enumerate(parsed.hands)
        ]
        tracked = self._state.update(detections, timestamp_ms / 1000.0)
        return ImageLandmarkResult(
            image_width=parsed.image_width,
            image_height=parsed.image_height,
            hands=tuple(hand.raw.astype(np.float32, copy=False) for hand in tracked),
            handedness=tuple(hand.handedness for hand in tracked),
            confidence=tuple(hand.score for hand in tracked),
            track_ids=tuple(hand.track_id for hand in tracked),
        )

    def reset_tracking(self) -> None:
        if self._state is not None:
            self._state.reset()

    def reset_video(self) -> None:
        self.reset_tracking()

    def close(self) -> None:
        landmarker = getattr(self, "_landmarker", None)
        if landmarker is not None:
            landmarker.close()
            self._landmarker = None

    def __enter__(self) -> "HandLandmarkExtractor":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
