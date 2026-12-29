"""Pure-PyTorch GPU 37-dimensional hand geometry features from normalized landmarks."""

from __future__ import annotations

import torch

HAND_GEOMETRY_DIM = 37

# MediaPipe 21-landmark indices:
# wrist=0; thumb=1..4; index=5..8; middle=9..12; ring=13..16; pinky=17..20.
_ANGLE_TRIPLETS: tuple[tuple[int, int, int], ...] = (
    # Thumb: CMC, MCP, IP
    (0, 1, 2),
    (1, 2, 3),
    (2, 3, 4),
    # Index: MCP, PIP, DIP
    (0, 5, 6),
    (5, 6, 7),
    (6, 7, 8),
    # Middle: MCP, PIP, DIP
    (0, 9, 10),
    (9, 10, 11),
    (10, 11, 12),
    # Ring: MCP, PIP, DIP
    (0, 13, 14),
    (13, 14, 15),
    (14, 15, 16),
    # Pinky: MCP, PIP, DIP
    (0, 17, 18),
    (17, 18, 19),
    (18, 19, 20),
)

_DISTANCE_PAIRS: tuple[tuple[int, int], ...] = (
    (0, 4),
    (0, 8),
    (0, 12),
    (0, 16),
    (0, 20),
    (4, 8),
    (4, 12),
    (4, 16),
    (4, 20),
    (8, 12),
    (12, 16),
    (4, 5),
    (4, 9),
    (4, 13),
    (4, 17),
)

GEOMETRY_FEATURE_ORDER_37: tuple[str, ...] = (
    tuple(f"cos_angle_{a}_{b}_{c}" for a, b, c in _ANGLE_TRIPLETS)
    + tuple(f"dist_{i}_{j}" for i, j in _DISTANCE_PAIRS)
    + (
        "dx_8_12",
        "dz_8_12",
        "dz_4_6",
        "dz_4_10",
        "dz_4_14",
        "dx_4_9",
        "dx_4_13",
    )
)


def extract_hand_geometry(positions: torch.Tensor) -> torch.Tensor:
    """Compute 37 geometry features per frame from normalized ``[..., 3, 21]``.

    Returns tensor of shape ``[..., 37]`` on the same device and dtype:
    15 joint cosine angles + 15 Euclidean distances + 7 signed dx/dz deltas.
    """
    if positions.ndim < 2 or positions.shape[-2:] != (3, 21):
        raise ValueError(
            f"extract_hand_geometry expects [..., 3, 21], received {tuple(positions.shape)}."
        )
    pts = positions.transpose(-1, -2)  # [..., 21, 3]

    a_idx = [t[0] for t in _ANGLE_TRIPLETS]
    b_idx = [t[1] for t in _ANGLE_TRIPLETS]
    c_idx = [t[2] for t in _ANGLE_TRIPLETS]
    v1 = pts[..., a_idx, :] - pts[..., b_idx, :]
    v2 = pts[..., c_idx, :] - pts[..., b_idx, :]
    n1 = torch.sqrt((v1 * v1).sum(dim=-1).clamp_min(1e-12))
    n2 = torch.sqrt((v2 * v2).sum(dim=-1).clamp_min(1e-12))
    cos_angles = ((v1 * v2).sum(dim=-1) / (n1 * n2)).clamp(-1.0, 1.0)

    p_i = [pair[0] for pair in _DISTANCE_PAIRS]
    p_j = [pair[1] for pair in _DISTANCE_PAIRS]
    diff = pts[..., p_i, :] - pts[..., p_j, :]
    distances = torch.sqrt((diff * diff).sum(dim=-1).clamp_min(1e-12))

    signed = torch.stack(
        [
            pts[..., 8, 0] - pts[..., 12, 0],
            pts[..., 8, 2] - pts[..., 12, 2],
            pts[..., 4, 2] - pts[..., 6, 2],
            pts[..., 4, 2] - pts[..., 10, 2],
            pts[..., 4, 2] - pts[..., 14, 2],
            pts[..., 4, 0] - pts[..., 9, 0],
            pts[..., 4, 0] - pts[..., 13, 0],
        ],
        dim=-1,
    )
    return torch.cat((cos_angles, distances, signed), dim=-1)
