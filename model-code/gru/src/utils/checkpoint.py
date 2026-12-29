"""Simpan dan muat checkpoint secara atomik dengan skema kecil yang jelas.

Checkpoint baru membawa ``schema_version`` dan ``config_sha256``. Checkpoint
lama tanpa kunci itu tetap bisa dimuat: pemanggil membacanya sebagai skema 0
dan field yang hilang dianggap tidak ada.

Skema sengaja dibuat datar. Training menambah field yang dibutuhkan; modul ini
hanya memastikan checkpoint berupa mapping dengan ``model_state_dict``.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping

import torch

CHECKPOINT_SCHEMA_VERSION = 1


def canonical_config(config: Mapping[str, Any]) -> str:
    """Teks JSON stabil untuk hashing: kunci terurut, pemisah ringkas."""
    return json.dumps(config, sort_keys=True, separators=(",", ":"), default=str)


def config_sha256(config: Mapping[str, Any]) -> str:
    """SHA-256 dari teks config kanonis."""
    return hashlib.sha256(canonical_config(config).encode("utf-8")).hexdigest()


def save_checkpoint(path: str | Path, payload: Mapping[str, Any]) -> Path:
    """Tulis checkpoint secara atomik (file sementara + ``os.replace``).

    ``schema_version`` diisi jika belum ada. Jika payload berisi mapping
    ``config`` dan tidak ada ``config_sha256``, hash dihitung otomatis.
    Pemanggil menentukan path; fungsi ini menimpa file di path tersebut.
    """
    if not isinstance(payload, Mapping):
        raise ValueError("Payload checkpoint harus berupa mapping.")
    if "model_state_dict" not in payload:
        raise ValueError("Payload checkpoint harus berisi 'model_state_dict'.")
    if not isinstance(payload["model_state_dict"], Mapping):
        raise ValueError("'model_state_dict' pada checkpoint harus berupa mapping.")

    data = dict(payload)
    data.setdefault("schema_version", CHECKPOINT_SCHEMA_VERSION)
    if "config" in data and "config_sha256" not in data:
        config = data["config"]
        if not isinstance(config, Mapping):
            raise ValueError("'config' pada checkpoint harus berupa mapping.")
        data["config_sha256"] = config_sha256(config)

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        dir=target.parent, prefix=f".{target.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(descriptor, "wb") as stream:
            torch.save(data, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
    return target


def load_checkpoint(
    path: str | Path, map_location: str | torch.device = "cpu"
) -> dict[str, Any]:
    """Muat checkpoint dengan ``weights_only=True`` dan periksa bentuknya."""
    checkpoint_path = Path(path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint tidak ditemukan: {checkpoint_path}")
    payload = torch.load(checkpoint_path, map_location=map_location, weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError("Akar checkpoint harus berupa mapping.")
    if "model_state_dict" not in payload:
        raise ValueError("Checkpoint tidak punya 'model_state_dict'.")
    if not isinstance(payload["model_state_dict"], Mapping):
        raise ValueError("'model_state_dict' pada checkpoint harus berupa mapping.")
    return payload
