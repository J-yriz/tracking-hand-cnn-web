"""Fitur geometri tangan per frame dari 21 landmark ternormalisasi.

Dirancang untuk membedakan pasangan gestur yang mirip secara lokal:
- C vs O: jarak ujung ibu jari (4) ke ujung jari lain (8, 12, 16, 20).
- R vs U: jarak dan selisih koordinat x/z antara ujung telunjuk (8) dan tengah (12).
- M vs N vs S vs A: posisi 3D ujung ibu jari (4) terhadap pangkal jari (5, 9, 13, 17)
  serta kedalaman relatif (z) terhadap ruas tengah (6, 10, 14).
- Sudut tekuk 15 sendi jari dan jarak ujung jari ke pergelangan (0).
"""

from __future__ import annotations

import torch

#: 15 sudut sendi + 5 ujung-ke-pergelangan + 4 ibu jari-ke-ujung +
#: 4 ujung bersebelahan/silang R-U + 9 posisi ibu jari terhadap kepalan M/N/S.
HAND_GEOMETRY_DIM = 37

#: Triplet (a, b, c) untuk cosinus sudut di sendi b antara vektor (a - b) dan (c - b).
JOINT_ANGLE_TRIPLETS: tuple[tuple[int, int, int], ...] = (
    (0, 1, 2),
    (1, 2, 3),
    (2, 3, 4),
    (0, 5, 6),
    (5, 6, 7),
    (6, 7, 8),
    (0, 9, 10),
    (9, 10, 11),
    (10, 11, 12),
    (0, 13, 14),
    (13, 14, 15),
    (14, 15, 16),
    (0, 17, 18),
    (17, 18, 19),
    (18, 19, 20),
)

_DISTANCE_PAIRS: tuple[tuple[int, int], ...] = (
    # ujung jari ke pergelangan (5)
    (0, 4),
    (0, 8),
    (0, 12),
    (0, 16),
    (0, 20),
    # ujung ibu jari ke ujung jari lain: C vs O (4)
    (4, 8),
    (4, 12),
    (4, 16),
    (4, 20),
    # jarak antar ujung jari berdekatan: R/U/V/W (2)
    (8, 12),
    (12, 16),
    # posisi ibu jari ke pangkal jari (MCP): A/S/N/M (4)
    (4, 5),
    (4, 9),
    (4, 13),
    (4, 17),
)


def extract_hand_geometry(positions: torch.Tensor) -> torch.Tensor:
    """Hitung 37 fitur geometri per frame dari tensor ``[..., 3, 21]``.

    Input diasumsikan sudah dinormalisasi relatif pergelangan dan skala tangan.
    Operasi aman terhadap frame padding bernilai nol.
    """
    if positions.ndim < 2 or positions.shape[-2:] != (3, 21):
        raise ValueError(
            f"extract_hand_geometry butuh bentuk [..., 3, 21], diterima {tuple(positions.shape)}."
        )

    # [..., 21, 3]
    pts = positions.transpose(-1, -2)

    a_idx = [t[0] for t in JOINT_ANGLE_TRIPLETS]
    b_idx = [t[1] for t in JOINT_ANGLE_TRIPLETS]
    c_idx = [t[2] for t in JOINT_ANGLE_TRIPLETS]
    v1 = pts[..., a_idx, :] - pts[..., b_idx, :]
    v2 = pts[..., c_idx, :] - pts[..., b_idx, :]
    n1 = torch.sqrt((v1 * v1).sum(dim=-1).clamp_min(1e-12))
    n2 = torch.sqrt((v2 * v2).sum(dim=-1).clamp_min(1e-12))
    cos_angles = ((v1 * v2).sum(dim=-1) / (n1 * n2)).clamp(-1.0, 1.0)

    p_i = [pair[0] for pair in _DISTANCE_PAIRS]
    p_j = [pair[1] for pair in _DISTANCE_PAIRS]
    diff = pts[..., p_i, :] - pts[..., p_j, :]
    distances = torch.sqrt((diff * diff).sum(dim=-1).clamp_min(1e-12))

    # Delta bertanda khusus pasangan R vs U (silang telunjuk-tengah) dan M/N/S (ibu jari).
    signed = torch.stack(
        [
            pts[..., 8, 0] - pts[..., 12, 0],  # dx(8, 12): silang R vs U
            pts[..., 8, 2] - pts[..., 12, 2],  # dz(8, 12): tumpuk R vs U
            pts[..., 4, 2]
            - pts[..., 6, 2],  # dz(4, 6): ibu jari depan/belakang telunjuk
            pts[..., 4, 2] - pts[..., 10, 2],  # dz(4, 10): depan/belakang tengah
            pts[..., 4, 2] - pts[..., 14, 2],  # dz(4, 14): depan/belakang manis
            pts[..., 4, 0]
            - pts[..., 9, 0],  # dx(4, 9): jangkauan lateral ibu jari ke N
            pts[..., 4, 0] - pts[..., 13, 0],  # dx(4, 13): jangkauan lateral ke M
        ],
        dim=-1,
    )

    return torch.cat((cos_angles, distances, signed), dim=-1)
