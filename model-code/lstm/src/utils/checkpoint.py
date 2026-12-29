"""Atomic checkpoint persistence with schema version and config hash."""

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
    return json.dumps(config, sort_keys=True, separators=(",", ":"), default=str)


def config_sha256(config: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_config(config).encode("utf-8")).hexdigest()


def save_checkpoint(path: str | Path, payload: Mapping[str, Any]) -> Path:
    if not isinstance(payload, Mapping):
        raise ValueError("Checkpoint payload must be a mapping.")
    if "model_state_dict" not in payload:
        raise ValueError("Checkpoint payload must contain 'model_state_dict'.")
    if not isinstance(payload["model_state_dict"], Mapping):
        raise ValueError("Checkpoint 'model_state_dict' must be a mapping.")

    data = dict(payload)
    data.setdefault("schema_version", CHECKPOINT_SCHEMA_VERSION)
    if "config" in data and "config_sha256" not in data:
        config = data["config"]
        if not isinstance(config, Mapping):
            raise ValueError("Checkpoint 'config' must be a mapping.")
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
    checkpoint_path = Path(path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    payload = torch.load(checkpoint_path, map_location=map_location, weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError("Checkpoint root must be a mapping.")
    if "model_state_dict" not in payload:
        raise ValueError("Checkpoint is missing 'model_state_dict'.")
    if not isinstance(payload["model_state_dict"], Mapping):
        raise ValueError("Checkpoint 'model_state_dict' must be a mapping.")
    return payload
