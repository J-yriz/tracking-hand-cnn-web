"""Runtime inference for gesture models configured in the website catalog."""

from __future__ import annotations

import json
import math
import os
import shutil
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = BASE_DIR / "config.json"
WINDOW_STRIDE = 10
PREDICTION_SMOOTHING_WINDOW = 1

_import_lock = threading.RLock()
_inference_lock = threading.RLock()
_runtime_lock = threading.RLock()
_download_lock = threading.RLock()
_runtimes: dict[tuple[Any, ...], "ModelRuntime"] = {}
_sessions: dict[str, "LiveSession"] = {}
_sessions_lock = threading.RLock()


class InferenceError(RuntimeError):
    """Kesalahan yang aman ditampilkan ke pengguna."""

    status_code = 400


class CheckpointUnavailable(InferenceError):
    status_code = 409


class ModelLoadError(InferenceError):
    status_code = 500


class ModelConfigError(ModelLoadError):
    pass


class InvalidInput(InferenceError):
    status_code = 400


class NoGestureDetected(InferenceError):
    status_code = 422


def _config_path() -> Path:
    value = os.environ.get("GESTURE_CONFIG_PATH")
    return Path(value).expanduser().resolve() if value else DEFAULT_CONFIG_PATH


def model_config() -> dict[str, Any]:
    config_path = _config_path()
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ModelConfigError(
            f"Konfigurasi model tidak bisa dibaca: {config_path}: {exc}"
        ) from exc
    if not isinstance(config, dict) or not isinstance(config.get("models"), list):
        raise ModelConfigError("Konfigurasi wajib berisi daftar 'models'.")
    if not isinstance(config.get("inference", {}), dict):
        raise ModelConfigError("'inference' harus berupa objek.")
    if not isinstance(config.get("download_cache", "models/huggingface"), str):
        raise ModelConfigError("'download_cache' harus berupa path string.")
    max_upload_mb = config.get("max_upload_mb", 150)
    if (
        isinstance(max_upload_mb, bool)
        or not isinstance(max_upload_mb, int)
        or max_upload_mb < 1
    ):
        raise ModelConfigError("'max_upload_mb' harus berupa integer positif.")
    extensions = config.get(
        "video_extensions", ["mp4", "mov", "avi", "mkv", "webm", "m4v"]
    )
    if not isinstance(extensions, list) or not extensions:
        raise ModelConfigError("'video_extensions' harus berupa daftar ekstensi.")
    normalized_extensions = [
        str(extension).lower().lstrip(".") for extension in extensions
    ]
    if any(
        not extension or not extension.isascii() or not extension.isalnum()
        for extension in normalized_extensions
    ):
        raise ModelConfigError("'video_extensions' berisi ekstensi tidak valid.")
    config["video_extensions"] = list(dict.fromkeys(normalized_extensions))

    seen: set[str] = set()
    normalized: list[dict[str, Any]] = []
    for item in config["models"]:
        if not isinstance(item, dict):
            raise ModelConfigError("Setiap entri 'models' harus berupa objek.")
        model_id = str(item.get("id", "")).strip().lower()
        architecture = str(item.get("architecture", "")).strip().lower()
        source = str(item.get("source", "local")).strip().lower()
        repo_id = str(item.get("repo_id", "")).strip()
        revision = str(item.get("revision") or "main").strip()
        seeds = item.get("seeds")
        if not model_id or not model_id.replace("-", "").replace("_", "").isalnum():
            raise ModelConfigError(f"ID model tidak valid: {model_id!r}.")
        if model_id in seen:
            raise ModelConfigError(f"ID model duplikat: {model_id!r}.")
        if architecture not in {"gru", "lstm"}:
            raise ModelConfigError(
                f"Arsitektur {architecture!r} belum didukung untuk model {model_id!r}."
            )
        if source not in {"local", "huggingface"}:
            raise ModelConfigError(
                f"Source {source!r} belum didukung untuk model {model_id!r}."
            )
        if source == "huggingface" and not repo_id:
            raise ModelConfigError(
                f"Model {model_id!r} dengan source 'huggingface' wajib punya 'repo_id'."
            )
        if not isinstance(seeds, list) or not seeds:
            raise ModelConfigError(f"Model {model_id!r} harus memiliki daftar seeds.")
        try:
            if any(
                isinstance(seed, bool)
                or isinstance(seed, float)
                and not seed.is_integer()
                for seed in seeds
            ):
                raise ValueError
            seed_values = [int(seed) for seed in seeds]
        except (TypeError, ValueError) as exc:
            raise ModelConfigError(
                f"Daftar seeds model {model_id!r} tidak valid."
            ) from exc
        if len(set(seed_values)) != len(seed_values):
            raise ModelConfigError(f"Daftar seeds model {model_id!r} berisi duplikat.")
        if any(seed < 0 for seed in seed_values):
            raise ModelConfigError(
                f"Daftar seeds model {model_id!r} tidak boleh negatif."
            )
        if not isinstance(item.get("inference", {}), dict):
            raise ModelConfigError(
                f"'inference' model {model_id!r} harus berupa objek."
            )
        seen.add(model_id)
        normalized.append(
            {
                **item,
                "id": model_id,
                "architecture": architecture,
                "source": source,
                "repo_id": repo_id,
                "revision": revision,
                "seeds": seed_values,
                "name": str(item.get("name") or model_id.upper()),
                "description": str(item.get("description") or architecture.upper()),
            }
        )
    config["models"] = normalized
    model_ids = {model["id"] for model in normalized}
    if config.get("default_model") is not None:
        config["default_model"] = str(config["default_model"]).strip().lower()
        if config["default_model"] not in model_ids:
            raise ModelConfigError(
                "'default_model' harus cocok dengan salah satu ID model."
            )
    default_model = next(
        (model for model in normalized if model["id"] == config.get("default_model")),
        normalized[0] if normalized else None,
    )
    if default_model and config.get("default_seed") is not None:
        try:
            if isinstance(config["default_seed"], bool) or (
                isinstance(config["default_seed"], float)
                and not config["default_seed"].is_integer()
            ):
                raise ValueError
            default_seed = int(config["default_seed"])
        except (TypeError, ValueError) as exc:
            raise ModelConfigError("'default_seed' harus berupa integer.") from exc
        if default_seed not in default_model["seeds"]:
            raise ModelConfigError("'default_seed' tidak tersedia pada model default.")
        config["default_seed"] = default_seed
    config["_path"] = config_path
    config["_root"] = config_path.parent
    return config


def _model_spec(model_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
    config = model_config()
    for model in config["models"]:
        if model["id"] == model_id:
            return config, model
    raise InvalidInput(f"Model tidak dikenal: {model_id!r}")


def _resolve_path(value: str | Path, base: Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def _checkpoint_filename(
    config: dict[str, Any], model: dict[str, Any], model_id: str, seed: int
) -> str:
    if "checkpoint_pattern" in model:
        template = str(model["checkpoint_pattern"])
    elif model.get("source") == "huggingface":
        template = "final_model_{seed}.pt"
    else:
        template = str(
            config.get("checkpoint_pattern", "models/{model_id}/seed_{seed}.pt")
        )
    try:
        rendered = template.format(
            model_id=model_id,
            architecture=model["architecture"],
            seed=int(seed),
            repo_id=model.get("repo_id", ""),
        )
    except (KeyError, ValueError) as exc:
        raise ModelConfigError(f"checkpoint_pattern tidak valid: {exc}") from exc
    if Path(rendered).is_absolute() or ".." in Path(rendered).parts:
        raise ModelConfigError(
            "checkpoint_pattern harus berupa path relatif tanpa '..'."
        )
    return rendered


def checkpoint_path(model_id: str, seed: int) -> Path:
    config, model = _model_spec(model_id)
    override = os.environ.get("GESTURE_CHECKPOINT_ROOT")
    if override:
        return _resolve_path(override, Path.cwd()) / model_id / f"seed_{int(seed)}.pt"
    rendered = _checkpoint_filename(config, model, model_id, seed)
    if model.get("source") == "huggingface":
        cache_root = _resolve_path(
            str(config.get("download_cache", "models/huggingface")),
            config["_root"],
        )
        repo_cache = str(model["repo_id"]).replace("/", "--")
        revision_cache = str(model.get("revision") or "main").replace("/", "--")
        return cache_root / repo_cache / revision_cache / rendered
    return _resolve_path(rendered, config["_root"])


def _huggingface_url(model_id: str, seed: int) -> str:
    config, model = _model_spec(model_id)
    render = _checkpoint_filename(config, model, model_id, seed)
    repo_id = urllib.parse.quote(str(model["repo_id"]), safe="/")
    revision = urllib.parse.quote(str(model.get("revision") or "main"), safe="")
    filename = urllib.parse.quote(render, safe="/")
    return f"https://huggingface.co/{repo_id}/resolve/{revision}/{filename}"


def _download_checkpoint(model_id: str, seed: int, destination: Path) -> Path:
    _, model = _model_spec(model_id)
    url = _huggingface_url(model_id, seed)
    headers = {"User-Agent": "tracking-hand-cnn-web/1.0"}
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_path = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.part")
    try:
        request = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(request, timeout=60) as response:
            with temp_path.open("wb") as stream:
                shutil.copyfileobj(response, stream)
        if temp_path.stat().st_size == 0:
            temp_path.unlink(missing_ok=True)
            raise ModelLoadError(f"Checkpoint kosong dari Hugging Face: {url}")
        temp_path.replace(destination)
    except urllib.error.HTTPError as exc:
        temp_path.unlink(missing_ok=True)
        if exc.code == 404:
            raise CheckpointUnavailable(
                f"Checkpoint {model['name']} seed {seed} tidak ditemukan di {url}"
            ) from exc
        if exc.code in {401, 403}:
            raise ModelLoadError(
                f"Akses Hugging Face ditolak untuk {url}. Periksa HF_TOKEN bila repo privat."
            ) from exc
        raise ModelLoadError(
            f"Gagal mengunduh checkpoint {model['name']} seed {seed}: HTTP {exc.code}"
        ) from exc
    except urllib.error.URLError as exc:
        temp_path.unlink(missing_ok=True)
        raise ModelLoadError(
            f"Gagal mengunduh checkpoint {model['name']} seed {seed}: {exc.reason}"
        ) from exc
    except OSError as exc:
        temp_path.unlink(missing_ok=True)
        raise ModelLoadError(
            f"Gagal menyimpan checkpoint {model['name']} seed {seed}: {exc}"
        ) from exc
    return destination


def _ensure_checkpoint(model_id: str, seed: int, model: dict[str, Any]) -> Path:
    path = checkpoint_path(model_id, seed)
    if path.is_file():
        return path
    if model.get("source") == "huggingface" and not os.environ.get(
        "GESTURE_CHECKPOINT_ROOT"
    ):
        with _download_lock:
            if not path.is_file():
                return _download_checkpoint(model_id, seed, path)
            return path
    raise CheckpointUnavailable(
        f"Checkpoint {model['name']} seed {seed} belum tersedia. "
        f"Letakkan file model di: {path}"
    )


def code_path(model_id: str) -> Path:
    config, model = _model_spec(model_id)
    value = str(model.get("code_path", ""))
    if not value:
        raise ModelConfigError(f"Model {model_id!r} belum mengatur 'code_path'.")
    return _resolve_path(value, config["_root"])


def asset_path(model_id: str) -> Path:
    config, model = _model_spec(model_id)
    value = str(model.get("model_asset", "models/hand_landmarker.task"))
    return _resolve_path(value, code_path(model_id))


def inference_options(config: dict[str, Any], model: dict[str, Any]) -> dict[str, Any]:
    return {
        **config.get("inference", {}),
        **model.get("inference", {}),
    }


def inference_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def model_catalog() -> list[dict[str, Any]]:
    catalog: list[dict[str, Any]] = []
    for model in model_config()["models"]:
        for seed in model["seeds"]:
            path = checkpoint_path(model["id"], seed)
            remote = model["source"] == "huggingface"
            catalog.append(
                {
                    "architecture": model["id"],
                    "name": model["name"],
                    "description": model["description"],
                    "seed": seed,
                    "source": model["source"],
                    "available": path.is_file() or remote,
                    "downloaded": path.is_file(),
                    "path": str(path),
                }
            )
    return catalog


def _top_k(
    probabilities: np.ndarray, class_names: list[str], k: int = 5
) -> list[dict[str, Any]]:
    values = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    order = np.argsort(-values, kind="stable")[:k]
    return [
        {
            "label": str(class_names[int(index)]),
            "probability": float(values[int(index)]),
        }
        for index in order
    ]


@dataclass
class ModelRuntime:
    architecture: str
    model_type: str
    name: str
    seed: int
    checkpoint: Path
    class_names: list[str]
    sequence_length: int
    normalization: dict[str, Any]
    modality: str
    predictor: Any
    extractor_cls: Any
    selector_cls: Any
    buffer_cls: Any
    smoother_cls: Any
    normalize: Any
    to_channels_first: Any
    multiple_hands_error: type[Exception]
    model_asset: Path
    options: dict[str, Any]

    def make_extractor(self) -> Any:
        return self.extractor_cls(
            self.model_asset,
            max_num_hands=int(self.options.get("max_num_hands", 2)),
            min_hand_detection_confidence=float(
                self.options.get("min_hand_detection_confidence", 0.5)
            ),
            min_hand_presence_confidence=float(
                self.options.get("min_hand_presence_confidence", 0.5)
            ),
            min_tracking_confidence=float(
                self.options.get("min_tracking_confidence", 0.5)
            ),
            running_mode="VIDEO",
        )

    def make_selector(self) -> Any:
        return self.selector_cls(
            policy=str(self.options.get("hand_selection", "tracked")),
            hand_index=int(self.options.get("hand_index", 0)),
        )

    def make_buffer(self) -> Any:
        return self.buffer_cls(
            sequence_length=self.sequence_length,
            stride=int(self.options.get("window_stride", WINDOW_STRIDE)),
        )

    def make_smoother(self) -> Any:
        return self.smoother_cls(
            window_size=int(
                self.options.get(
                    "prediction_smoothing_window", PREDICTION_SMOOTHING_WINDOW
                )
            )
        )


def _load_runtime(model_id: str, seed: int) -> ModelRuntime:
    config, spec = _model_spec(model_id)
    options = inference_options(config, spec)
    model_type = spec["architecture"]
    path = _ensure_checkpoint(model_id, seed, spec)
    repo = code_path(model_id)
    if not repo.is_dir():
        raise ModelLoadError(
            f"Folder kode model {spec['name']} tidak ditemukan: {repo}"
        )

    with _import_lock:
        for name in list(sys.modules):
            if name == "src" or name.startswith("src."):
                del sys.modules[name]
        sys.path.insert(0, str(repo))
        try:
            import importlib

            predictor_mod = importlib.import_module("src.inference.predictor")
            landmarks_mod = importlib.import_module("src.features.hand_landmarks")
            selection_mod = importlib.import_module(
                "src.features.temporal_hand_selection"
            )
            buffer_mod = importlib.import_module("src.features.temporal_buffer")
            norm_mod = importlib.import_module("src.features.landmark_normalization")

            try:
                device = inference_device()
                loaded = predictor_mod.load_sequence_checkpoint(path, device=device)
            except Exception as exc:
                raise ModelLoadError(
                    f"Gagal memuat checkpoint {spec['name']} seed {seed}: {exc}"
                ) from exc

            if loaded.get("wrist_trajectory"):
                raise ModelLoadError(
                    "Checkpoint memakai wrist trajectory; streaming belum didukung."
                )

            predictor_kwargs: dict[str, Any] = {
                "model": loaded["model"],
                "class_names": loaded["class_names"],
                "device": device,
                "sequence_length": loaded["sequence_length"],
                "modality": loaded["modality"],
                "selected_landmarks": loaded["selected_landmarks"],
            }
            if model_type == "gru":
                predictor_kwargs["wrist_trajectory"] = False
            predictor = predictor_mod.SequencePredictor(**predictor_kwargs)

            return ModelRuntime(
                architecture=model_id,
                model_type=model_type,
                name=spec["name"],
                seed=int(seed),
                checkpoint=path,
                class_names=list(loaded["class_names"]),
                sequence_length=int(loaded["sequence_length"]),
                normalization=dict(loaded["normalization"]),
                modality=str(loaded["modality"]),
                predictor=predictor,
                extractor_cls=landmarks_mod.HandLandmarkExtractor,
                selector_cls=selection_mod.TemporalHandSelector,
                buffer_cls=buffer_mod.TemporalWindowBuffer,
                smoother_cls=buffer_mod.PredictionSmoother,
                normalize=norm_mod.normalize_landmarks,
                to_channels_first=norm_mod.landmarks_to_channels_first,
                multiple_hands_error=landmarks_mod.MultipleHandsDetectedError,
                model_asset=asset_path(model_id),
                options=options,
            )
        finally:
            try:
                sys.path.remove(str(repo))
            except ValueError:
                pass


def get_runtime(architecture: str, seed: int) -> ModelRuntime:
    _, spec = _model_spec(architecture)
    if int(seed) not in spec["seeds"]:
        raise InvalidInput(f"Seed tidak tersedia untuk model {spec['name']}: {seed!r}")
    path = _ensure_checkpoint(architecture, int(seed), spec)
    stat = path.stat()
    config_stat = _config_path().stat()
    key = (
        architecture,
        int(seed),
        str(path),
        stat.st_mtime_ns,
        stat.st_size,
        str(code_path(architecture)),
        str(asset_path(architecture)),
        config_stat.st_mtime_ns,
    )
    with _runtime_lock:
        cached = _runtimes.get(key)
        if cached is not None:
            return cached
        with _inference_lock:
            runtime = _load_runtime(architecture, int(seed))
            _runtimes[key] = runtime
        return runtime


def _landmarks_for_overlay(landmarks: np.ndarray) -> list[list[float]]:
    points = np.asarray(landmarks, dtype=np.float64)[:, :2]
    return [[round(float(x), 5), round(float(y), 5)] for x, y in points]


class LiveSession:
    def __init__(self, runtime: ModelRuntime) -> None:
        self.runtime = runtime
        self.extractor = runtime.make_extractor()
        self.selector = runtime.make_selector()
        self.buffer = runtime.make_buffer()
        self.smoother = runtime.make_smoother()
        self.last_timestamp_ms = -1
        self.updated_at = time.monotonic()

    def close(self) -> None:
        try:
            self.extractor.close()
        except Exception:
            pass

    def reset_sequence(self) -> None:
        self.selector.reset()
        self.buffer.reset()
        self.smoother.reset()

    def process(self, frame_bgr: np.ndarray, timestamp_ms: int) -> dict[str, Any]:
        self.updated_at = time.monotonic()
        self.last_timestamp_ms = max(int(timestamp_ms), self.last_timestamp_ms + 1)
        height, width = frame_bgr.shape[:2]
        try:
            detection = self.extractor.detect_bgr(
                frame_bgr, timestamp_ms=self.last_timestamp_ms
            )
        except ValueError as exc:
            raise InvalidInput(str(exc)) from exc

        if not detection.hands:
            self.reset_sequence()
            return {
                "status": "no_hand",
                "buffered": 0,
                "sequence_length": self.runtime.sequence_length,
                "landmarks": None,
            }

        try:
            selected = self.selector.select(detection)
        except self.runtime.multiple_hands_error:
            self.reset_sequence()
            return {
                "status": "multiple_hands",
                "buffered": 0,
                "sequence_length": self.runtime.sequence_length,
                "landmarks": None,
            }
        if selected is None:
            self.reset_sequence()
            return {
                "status": "no_hand",
                "buffered": 0,
                "sequence_length": self.runtime.sequence_length,
                "landmarks": None,
            }

        normalization = self.runtime.normalization
        normalized = self.runtime.normalize(
            selected.landmarks,
            int(width),
            int(height),
            origin_index=normalization["origin_index"],
            scale_reference_index=normalization["scale_reference_index"],
            epsilon=normalization["epsilon"],
            aspect_correct_y=normalization["aspect_correct_y"],
        )
        channels_first = self.runtime.to_channels_first(normalized)
        window = self.buffer.push(channels_first)
        landmarks = _landmarks_for_overlay(selected.landmarks)

        if window is None:
            return {
                "status": "buffering",
                "buffered": int(self.buffer.buffered_count),
                "sequence_length": self.runtime.sequence_length,
                "landmarks": landmarks,
            }

        started = time.perf_counter()
        probabilities, label, confidence = self.runtime.predictor.predict(window)
        inference_ms = (time.perf_counter() - started) * 1000.0
        display_index, display_confidence = self.smoother.update(probabilities)
        display_label = self.runtime.class_names[int(display_index)]
        return {
            "status": "prediction",
            "buffered": int(self.buffer.buffered_count),
            "sequence_length": self.runtime.sequence_length,
            "landmarks": landmarks,
            "label": str(label),
            "confidence": float(confidence),
            "display_label": str(display_label),
            "display_confidence": float(display_confidence),
            "inference_ms": float(inference_ms),
            "top5": _top_k(probabilities, self.runtime.class_names),
        }


def start_live_session(architecture: str, seed: int) -> dict[str, Any]:
    runtime = get_runtime(architecture, seed)
    session_id = uuid.uuid4().hex
    try:
        session = LiveSession(runtime)
    except Exception as exc:
        raise ModelLoadError(f"Gagal menyiapkan kamera: {exc}") from exc
    with _sessions_lock:
        _sessions[session_id] = session
    return {
        "session_id": session_id,
        "sequence_length": runtime.sequence_length,
        "architecture": architecture,
        "model_name": runtime.name,
        "seed": int(seed),
        "classes": runtime.class_names,
    }


def process_live_frame(session_id: str, frame_bytes: bytes) -> dict[str, Any]:
    if not frame_bytes:
        raise InvalidInput("Frame kamera kosong.")
    image = cv2.imdecode(np.frombuffer(frame_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise InvalidInput("Frame kamera tidak bisa dibaca.")
    with _inference_lock:
        with _sessions_lock:
            session = _sessions.get(session_id)
        if session is None:
            raise InvalidInput("Sesi kamera tidak ditemukan atau sudah berhenti.")
        return session.process(image, int(time.monotonic() * 1000))


def stop_live_session(session_id: str) -> bool:
    with _inference_lock:
        with _sessions_lock:
            session = _sessions.pop(session_id, None)
        if session is None:
            return False
        session.close()
    return True


def discard_stale_sessions(max_idle_seconds: int = 600) -> None:
    cutoff = time.monotonic() - max_idle_seconds
    with _inference_lock:
        with _sessions_lock:
            stale = [
                key for key, value in _sessions.items() if value.updated_at < cutoff
            ]
            expired = [_sessions.pop(key) for key in stale]
        for session in expired:
            session.close()


def analyze_video(architecture: str, seed: int, video_path: Path) -> dict[str, Any]:
    runtime = get_runtime(architecture, seed)
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise InvalidInput(
            "Video tidak bisa dibaca. Gunakan format MP4, AVI, atau MOV."
        )

    extractor = None
    try:
        source_fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not math.isfinite(source_fps) or source_fps <= 0:
            source_fps = 30.0
        source_fps = min(source_fps, 240.0)
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        extractor = runtime.make_extractor()
        selector = runtime.make_selector()
        buffer = runtime.make_buffer()
        smoother = runtime.make_smoother()
        normalization = runtime.normalization

        frame_index = 0
        hand_frames = 0
        no_hand_frames = 0
        windows = 0
        probability_total = np.zeros(len(runtime.class_names), dtype=np.float64)
        last_timestamp_ms = -1
        status_counts: dict[str, int] = {}

        with _inference_lock:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                height, width = frame.shape[:2]
                timestamp_ms = int(round((frame_index / source_fps) * 1000.0))
                timestamp_ms = max(timestamp_ms, last_timestamp_ms + 1)
                last_timestamp_ms = timestamp_ms
                try:
                    detection = extractor.detect_bgr(frame, timestamp_ms=timestamp_ms)
                except ValueError:
                    no_hand_frames += 1
                    status_counts["detect_failed"] = (
                        status_counts.get("detect_failed", 0) + 1
                    )
                    frame_index += 1
                    continue

                if not detection.hands:
                    no_hand_frames += 1
                    selector.reset()
                    buffer.reset()
                    smoother.reset()
                    status_counts["no_hand_detected"] = (
                        status_counts.get("no_hand_detected", 0) + 1
                    )
                    frame_index += 1
                    continue

                try:
                    selected = selector.select(detection)
                except runtime.multiple_hands_error:
                    selected = None
                if selected is None:
                    no_hand_frames += 1
                    selector.reset()
                    buffer.reset()
                    smoother.reset()
                    status_counts["hand_selection_missing"] = (
                        status_counts.get("hand_selection_missing", 0) + 1
                    )
                    frame_index += 1
                    continue

                hand_frames += 1
                status_counts["success"] = status_counts.get("success", 0) + 1
                try:
                    normalized = runtime.normalize(
                        selected.landmarks,
                        int(width),
                        int(height),
                        origin_index=normalization["origin_index"],
                        scale_reference_index=normalization["scale_reference_index"],
                        epsilon=normalization["epsilon"],
                        aspect_correct_y=normalization["aspect_correct_y"],
                    )
                    channels_first = runtime.to_channels_first(normalized)
                    window = buffer.push(channels_first)
                except ValueError:
                    buffer.reset()
                    window = None

                if window is not None:
                    probabilities, _, _ = runtime.predictor.predict(window)
                    smoother.update(probabilities)
                    probability_total += probabilities
                    windows += 1
                frame_index += 1
    finally:
        capture.release()
        if extractor is not None:
            extractor.close()

    if windows == 0:
        raise NoGestureDetected(
            "Tidak ada gestur yang cukup terdeteksi. Pastikan tangan terlihat jelas "
            "dan video cukup panjang (minimal 30 frame tangan)."
        )

    mean_probabilities = probability_total / float(windows)
    ranked = _top_k(mean_probabilities, runtime.class_names, k=len(runtime.class_names))
    dominant = ranked[0]
    return {
        "architecture": architecture,
        "model_name": runtime.name,
        "seed": int(seed),
        "frames_processed": frame_index,
        "frames_with_hand": hand_frames,
        "frames_without_hand": no_hand_frames,
        "windows": windows,
        "label": dominant["label"],
        "confidence": dominant["probability"],
        "top5": ranked[:5],
        "source_fps": source_fps,
        "reported_frame_count": total_frames,
        "status_counts": status_counts,
        "classes": runtime.class_names,
        "sequence_length": runtime.sequence_length,
    }
