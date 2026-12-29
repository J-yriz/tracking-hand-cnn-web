"""Streamlit interface for the gesture inference website."""

from __future__ import annotations

import tempfile
import threading
import time
from pathlib import Path

import streamlit as st
from streamlit_webrtc import webrtc_streamer

from inference import (
    InferenceError,
    LiveSession,
    analyze_video,
    get_runtime,
    inference_device,
    model_catalog,
    model_config,
)


def _show_prediction(
    label: str, confidence: float, top5: list[dict], caption: str
) -> None:
    columns = st.columns(3)
    columns[0].metric("Prediksi", label)
    columns[1].metric("Keyakinan", f"{confidence * 100:.1f}%")
    columns[2].metric("Top-5", str(len(top5)))
    st.progress(max(0.0, min(1.0, confidence)))
    st.caption(caption)
    if top5:
        st.dataframe(
            [
                {
                    "Kelas": item.get("label", "?"),
                    "Probabilitas": f"{float(item.get('probability', 0.0)) * 100:.1f}%",
                }
                for item in top5
            ],
            hide_index=True,
        )


def _render_result(result: dict) -> None:
    confidence = float(result.get("confidence", 0.0))
    label = str(result.get("label", "?"))
    model_name = result.get("model_name") or result.get("architecture", "")
    class_names = result.get("classes") or []
    _show_prediction(
        label,
        confidence,
        result.get("top5") or [],
        f"{model_name} · seed {result.get('seed')} · "
        f"{str(inference_device()).upper()} · "
        f"{result.get('frames_processed', 0)} frame · "
        f"{result.get('frames_with_hand', 0)} frame bertangan "
        f"({len(class_names)} kelas)",
    )


def _render_camera(model_id: str, seed: int) -> None:
    st.caption(
        "Izinkan browser memakai kamera. Frame diproses lokal di server dan tidak disimpan."
    )
    try:
        runtime = get_runtime(model_id, seed)
        session = LiveSession(runtime)
    except InferenceError as exc:
        st.error(str(exc))
        return

    shared: dict = {"lock": threading.Lock(), "result": None, "error": None}
    process_lock = threading.Lock()

    def video_frame_callback(frame):
        image = frame.to_ndarray(format="bgr24")
        try:
            with process_lock:
                result = session.process(image, int(time.monotonic() * 1000))
            with shared["lock"]:
                shared["result"] = result
                shared["error"] = None
        except Exception as exc:
            with shared["lock"]:
                shared["error"] = str(exc)
        return frame

    context = webrtc_streamer(
        key=f"camera-{model_id}-{seed}",
        video_frame_callback=video_frame_callback,
        rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
        media_stream_constraints={"video": {"facingMode": "user"}, "audio": False},
    )
    status_box = st.empty()
    result_box = st.empty()
    if not context.state.playing:
        status_box.info("Tekan START pada panel kamera untuk mulai.")
        session.close()
        return

    last_key = None
    try:
        while context.state.playing:
            with shared["lock"]:
                result = shared["result"]
                error = shared["error"]
            if error:
                status_box.error(f"Kamera gagal diproses: {error}")
            elif result is None:
                status_box.info("Menunggu frame kamera...")
            else:
                status = result.get("status")
                if status == "prediction":
                    label = str(
                        result.get("display_label") or result.get("label") or "?"
                    )
                    confidence = float(
                        result.get("display_confidence", result.get("confidence", 0.0))
                    )
                    key = (label, round(confidence, 3), result.get("buffered"))
                    if key != last_key:
                        last_key = key
                        status_box.success(
                            f"Prediksi: {label} · {confidence * 100:.1f}%"
                        )
                        result_box.empty()
                        with result_box.container():
                            _show_prediction(
                                label,
                                confidence,
                                result.get("top5") or [],
                                f"{model_id} · seed {seed} · "
                                f"{str(inference_device()).upper()}",
                            )
                else:
                    last_key = None
                    result_box.empty()
                    if status == "no_hand":
                        status_box.warning("Tangan belum terdeteksi.")
                    elif status == "multiple_hands":
                        status_box.warning("Lebih dari satu tangan terdeteksi.")
                    else:
                        status_box.info(
                            f"Mengumpulkan frame {result.get('buffered', 0)}/"
                            f"{result.get('sequence_length', 0)}"
                        )
            time.sleep(0.2)
    finally:
        session.close()


def _render_upload(
    model_id: str, seed: int, video_extensions: list[str], max_upload_mb: int
) -> None:
    uploaded = st.file_uploader(
        f"Unggah video (maksimal {max_upload_mb} MB)",
        type=video_extensions,
        accept_multiple_files=False,
    )
    if uploaded is None:
        return
    st.video(uploaded)
    if not st.button("Analisis video", type="primary"):
        return
    if uploaded.size > max_upload_mb * 1024 * 1024:
        st.error(f"Video lebih besar dari batas upload {max_upload_mb} MB.")
        return
    suffix = Path(uploaded.name).suffix.lower()
    if suffix.lstrip(".") not in video_extensions:
        st.error(
            "Format video tidak didukung. Gunakan: "
            + ", ".join(extension.upper() for extension in video_extensions)
        )
        return
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix="gesture-video-", suffix=suffix, delete=False
        ) as stream:
            temp_path = Path(stream.name)
            stream.write(uploaded.getvalue())
        with st.spinner("Memproses video..."):
            result = analyze_video(model_id, seed, temp_path)
        _render_result(result)
    except InferenceError as exc:
        st.error(str(exc))
    except Exception as exc:
        st.error(f"Gagal menganalisis video: {exc}")
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def render_app() -> None:
    st.set_page_config(
        page_title="Gesture Lab",
        page_icon="✋",
        layout="wide",
    )
    try:
        config = model_config()
        choices = [
            {
                "id": model["id"],
                "name": model["name"],
                "description": model["description"],
                "seeds": model["seeds"],
            }
            for model in config["models"]
        ]
    except InferenceError as exc:
        st.error(str(exc))
        return

    st.title(config.get("site_name", "Gesture Lab"))
    st.caption(f"{config.get('task_name', 'Gesture recognition')} · inference lokal")

    if not choices:
        st.error("Belum ada model di config.json.")
        return

    model_ids = [choice["id"] for choice in choices]
    default_model = config.get("default_model", model_ids[0])
    model_index = model_ids.index(default_model) if default_model in model_ids else 0
    model_id = st.selectbox(
        "Model",
        options=model_ids,
        index=model_index,
        format_func=lambda value: next(
            (
                f"{choice['name']} - {choice['description']}"
                for choice in choices
                if choice["id"] == value
            ),
            value,
        ),
    )
    selected_choice = next(choice for choice in choices if choice["id"] == model_id)
    seed_values = selected_choice["seeds"]
    default_seed = config.get("default_seed", seed_values[0])
    seed_index = seed_values.index(default_seed) if default_seed in seed_values else 0
    seed = st.selectbox("Seed", options=seed_values, index=seed_index)

    catalog = model_catalog()
    selected_entry = next(
        (
            entry
            for entry in catalog
            if entry["architecture"] == model_id and entry["seed"] == seed
        ),
        None,
    )
    if selected_entry:
        source = (
            "Hugging Face (diunduh saat pertama dipakai)"
            if selected_entry.get("source") == "huggingface"
            else "file lokal"
        )
        st.caption(f"Checkpoint: {source} · {inference_device().upper()}")

    source_mode = st.radio(
        "Sumber gestur",
        options=["Kamera", "Unggah video"],
        horizontal=True,
    )
    if source_mode == "Kamera":
        _render_camera(model_id, int(seed))
    else:
        video_extensions = [
            str(extension).lower().lstrip(".")
            for extension in config["video_extensions"]
        ]
        max_upload_mb = int(config.get("max_upload_mb", 150))
        _render_upload(model_id, int(seed), video_extensions, max_upload_mb)
