"""Streamlit interface for the gesture inference website."""

from __future__ import annotations

import tempfile
from pathlib import Path

import streamlit as st

from inference import (
    InferenceError,
    analyze_video,
    inference_device,
    model_catalog,
    model_config,
)


def _render_result(result: dict) -> None:
    confidence = float(result.get("confidence", 0.0))
    label = str(result.get("label", "?"))
    model_name = result.get("model_name") or result.get("architecture", "")
    class_names = result.get("classes") or []
    columns = st.columns(3)
    columns[0].metric("Prediksi", label)
    columns[1].metric("Keyakinan", f"{confidence * 100:.1f}%")
    columns[2].metric("Window", str(result.get("windows", 0)))
    st.progress(max(0.0, min(1.0, confidence)))
    st.caption(
        f"{model_name} · seed {result.get('seed')} · {str(inference_device()).upper()} · "
        f"{result.get('frames_processed', 0)} frame · "
        f"{result.get('frames_with_hand', 0)} frame bertangan "
        f"({len(class_names)} kelas)"
    )
    top5 = result.get("top5") or []
    if top5:
        st.subheader("Lima probabilitas tertinggi")
        st.table(
            [
                {
                    "Kelas": item.get("label", "?"),
                    "Probabilitas": f"{float(item.get('probability', 0.0)) * 100:.1f}%",
                }
                for item in top5
            ]
        )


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

    st.info(
        "Streamlit mendukung unggah video. Kamera live langsung tetap tersedia "
        "lewat versi Flask lokal."
    )

    video_extensions = [
        str(extension).lower().lstrip(".") for extension in config["video_extensions"]
    ]
    max_upload_mb = int(config.get("max_upload_mb", 150))
    uploaded = st.file_uploader(
        f"Unggah video (maksimal {max_upload_mb} MB)",
        type=video_extensions,
        accept_multiple_files=False,
    )
    if uploaded is not None:
        st.video(uploaded)
        if st.button("Analisis video", type="primary"):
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
                    result = analyze_video(model_id, int(seed), temp_path)
                _render_result(result)
            except InferenceError as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"Gagal menganalisis video: {exc}")
            finally:
                if temp_path is not None:
                    temp_path.unlink(missing_ok=True)
