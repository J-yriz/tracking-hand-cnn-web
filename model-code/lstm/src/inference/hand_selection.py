"""Select one tracked hand and feed strictly its raw landmarks to the gesture model."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any


def _bbox_area(
    bbox: tuple[float, float, float, float], image_width: int, image_height: int
) -> float:
    x0, y0, x1, y1 = bbox
    return (
        max(0.0, float(x1 - x0))
        * max(0.0, float(y1 - y0))
        * float(image_width * image_height)
    )


def select_model_hand(
    hands: Sequence[Any],
    previous_track_id: int | None,
    image_width: int,
    image_height: int,
) -> Any | None:
    if not hands:
        return None
    if previous_track_id is not None:
        for hand in hands:
            if int(hand.track_id) == int(previous_track_id):
                return hand
    return max(
        hands,
        key=lambda hand: (
            _bbox_area(hand.bbox, image_width, image_height),
            int(hand.track_id),
        ),
    )


def update_session_with_hands(
    session: Any,
    hands: Sequence[Any],
    previous_track_id: int | None,
    image_width: int,
    image_height: int,
) -> tuple[int | None, dict[str, Any] | None]:
    """Select one hand, pass ``hand.raw`` (never smoothed), reset when lost."""
    hand = select_model_hand(hands, previous_track_id, image_width, image_height)
    if hand is None:
        session.reset()
        return None, None
    result = session.update(hand.raw, image_width, image_height)
    return int(hand.track_id), result
