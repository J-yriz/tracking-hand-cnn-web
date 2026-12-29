"""Server lokal untuk website uji model gestur tangan."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import RequestEntityTooLarge

from inference import (
    InferenceError,
    InvalidInput,
    analyze_video,
    discard_stale_sessions,
    inference_device,
    model_config,
    model_catalog,
    process_live_frame,
    start_live_session,
    stop_live_session,
)

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_VIDEO_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}


def upload_settings(config: dict) -> tuple[int, set[str]]:
    max_upload_mb = int(config.get("max_upload_mb", 150))
    suffixes = {
        f".{str(extension).lower().lstrip('.')}"
        for extension in config.get("video_extensions", DEFAULT_VIDEO_SUFFIXES)
    }
    return max_upload_mb, suffixes


def create_app() -> Flask:
    app = Flask(__name__, template_folder="templates", static_folder="static")
    config = model_config()
    max_upload_mb, _ = upload_settings(config)
    app.config["MAX_CONTENT_LENGTH"] = max_upload_mb * 1024 * 1024
    app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0

    def render_index(status: int = 200):
        config = model_config()
        max_upload_mb, _ = upload_settings(config)
        body = render_template(
            "index.html",
            site_name=config.get("site_name", "Gesture Lab"),
            task_name=config.get("task_name", "Gesture recognition"),
            class_count=config.get("class_count"),
            max_upload_mb=max_upload_mb,
        )
        return (body, status) if status != 200 else body

    @app.get("/")
    def index():
        return render_index()

    @app.get("/favicon.ico")
    def favicon():
        return "", 204

    @app.get("/api/models")
    def api_models():
        config = model_config()
        max_upload_mb, video_suffixes = upload_settings(config)
        choices = [
            {
                "id": model["id"],
                "name": model["name"],
                "description": model["description"],
                "architecture": model["architecture"],
                "seeds": model["seeds"],
            }
            for model in config["models"]
        ]
        return jsonify(
            {
                "models": model_catalog(),
                "choices": choices,
                "default_model": config.get(
                    "default_model", choices[0]["id"] if choices else ""
                ),
                "default_seed": config.get(
                    "default_seed", choices[0]["seeds"][0] if choices else None
                ),
                "site_name": config.get("site_name", "Gesture Lab"),
                "task_name": config.get("task_name", "Gesture recognition"),
                "class_count": config.get("class_count"),
                "max_upload_mb": max_upload_mb,
                "video_extensions": sorted(
                    extension.lstrip(".") for extension in video_suffixes
                ),
                "device": inference_device(),
                "cuda_available": inference_device() == "cuda",
            }
        )

    @app.post("/api/live/start")
    def api_live_start():
        payload = request.get_json(silent=True) or {}
        architecture = str(payload.get("architecture", "")).lower()
        try:
            seed = int(payload.get("seed"))
        except (TypeError, ValueError):
            raise InvalidInput("Seed tidak valid.")
        discard_stale_sessions()
        return jsonify(start_live_session(architecture, seed))

    @app.post("/api/live/frame")
    def api_live_frame():
        session_id = request.form.get("session_id", "")
        upload = request.files.get("frame")
        if not session_id:
            raise InvalidInput("session_id wajib diisi.")
        if upload is None:
            raise InvalidInput("Frame kamera tidak ditemukan.")
        return jsonify(process_live_frame(session_id, upload.read()))

    @app.post("/api/live/stop")
    def api_live_stop():
        payload = request.get_json(silent=True) or {}
        session_id = str(payload.get("session_id", ""))
        stopped = stop_live_session(session_id)
        return jsonify({"stopped": stopped})

    @app.post("/api/predict/video")
    def api_predict_video():
        config = model_config()
        max_upload_mb, video_suffixes = upload_settings(config)
        request.max_content_length = max_upload_mb * 1024 * 1024
        architecture = str(request.form.get("architecture", "")).lower()
        try:
            seed = int(request.form.get("seed", ""))
        except (TypeError, ValueError):
            raise InvalidInput("Seed tidak valid.")
        upload = request.files.get("video")
        if upload is None or not upload.filename:
            raise InvalidInput("File video belum dipilih.")
        suffix = Path(upload.filename).suffix.lower()
        if suffix and suffix not in video_suffixes:
            raise InvalidInput(
                "Format video tidak didukung. Gunakan: "
                + ", ".join(sorted(video_suffixes))
            )

        temp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                prefix="gesture-video-", suffix=suffix or ".mp4", delete=False
            ) as stream:
                temp_path = Path(stream.name)
                upload.save(stream)
            result = analyze_video(architecture, seed, temp_path)
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)
        return jsonify(result)

    @app.errorhandler(InferenceError)
    def handle_inference_error(error: InferenceError):
        return jsonify({"error": str(error)}), error.status_code

    @app.errorhandler(RequestEntityTooLarge)
    def handle_too_large(_error: RequestEntityTooLarge):
        limit = request.max_content_length
        max_upload_mb = limit // (1024 * 1024) if limit else 150
        return (
            jsonify(
                {
                    "error": f"File terlalu besar. Batas upload adalah {max_upload_mb} MB."
                }
            ),
            413,
        )

    @app.errorhandler(404)
    def handle_not_found(_error):
        if request.path.startswith("/api/"):
            return jsonify({"error": "Endpoint tidak ditemukan."}), 404
        return render_index(404)

    @app.errorhandler(405)
    def handle_method_not_allowed(_error):
        if request.path.startswith("/api/"):
            return jsonify({"error": "Metode permintaan tidak didukung."}), 405
        return render_index(405)

    @app.errorhandler(500)
    def handle_server_error(_error):
        if request.path.startswith("/api/"):
            return (
                jsonify(
                    {"error": "Terjadi kesalahan internal saat memproses permintaan."}
                ),
                500,
            )
        return "Terjadi kesalahan internal.", 500

    return app


def _is_streamlit_runtime() -> bool:
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
    except Exception:
        return False
    return get_script_run_ctx() is not None


if _is_streamlit_runtime():
    from streamlit_ui import render_app

    render_app()
else:
    app = create_app()

    if __name__ == "__main__":
        port = int(os.environ.get("PORT", "7860"))
        app.run(host="127.0.0.1", port=port, debug=False, threaded=True)
