"""Streamlit interface for the gesture inference website."""

from __future__ import annotations

import html
import tempfile
import threading
import time
from pathlib import Path

import av
import cv2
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

STYLE = """
<style>
:root {
  --paper: #f2ebdd;
  --surface: #fffaf0;
  --ink: #17231d;
  --ink-soft: #24382e;
  --muted: #55635a;
  --line: #cfc5b2;
  --accent: #c34822;
  --accent-ink: #86300f;
  --accent-soft: #f6ded2;
  --ok: #23624a;
  --media: #18231d;
  --radius: 5px;
}
.stApp {
  background: var(--paper);
  color: var(--ink);
  font-family: "Avenir Next", "Segoe UI", "Helvetica Neue", sans-serif;
}
[data-testid="stHeader"] { background: transparent; }
footer { visibility: hidden; }
.block-container {
  max-width: 1240px;
  padding-top: 1.5rem;
  padding-bottom: 2rem;
}
h1, h2, h3, .gl-masthead h1, .gl-brand-mark {
  font-family: "Iowan Old Style", "Palatino Linotype", "Book Antiqua", Georgia, serif !important;
  color: var(--ink);
}
.gl-masthead {
  padding: 8px 0 28px;
  margin-bottom: 26px;
  border-bottom: 1px solid var(--ink);
}
.gl-bar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  margin-bottom: 42px;
}
.gl-brand {
  display: inline-flex;
  align-items: center;
  gap: 10px;
  color: var(--ink);
  font-weight: 650;
  font-size: 0.95rem;
}
.gl-brand-mark {
  display: inline-grid;
  place-items: center;
  width: 34px;
  height: 34px;
  border: 1px solid var(--ink);
  background: var(--surface);
  color: var(--accent-ink);
  font-size: 1.35rem;
  line-height: 1;
}
.gl-runtime {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  color: var(--muted);
  font-size: 0.84rem;
}
.gl-dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: var(--line);
}
.gl-dot.is-ready { background: var(--ok); }
.gl-dot.is-missing { background: var(--accent); }
.gl-kicker {
  margin: 0 0 10px;
  color: var(--accent-ink);
  font-size: 0.8rem;
  font-weight: 700;
  letter-spacing: 0.02em;
}
.gl-masthead h1 {
  max-width: 12ch;
  margin: 0;
  font-size: clamp(2.8rem, 6.2vw, 5.6rem);
  font-weight: 500;
  line-height: 0.94;
  letter-spacing: -0.035em;
}
.gl-masthead h1 em {
  color: var(--accent-ink);
  font-weight: 400;
}
.gl-lede {
  max-width: 38ch;
  margin: 18px 0 0;
  color: var(--muted);
  font-size: 1.02rem;
}
.gl-panel {
  border-top: 1px solid var(--ink);
  padding-top: 4px;
}
.gl-section {
  padding: 16px 0 18px;
  border-bottom: 1px solid var(--line);
}
.gl-section-title {
  display: flex;
  align-items: baseline;
  gap: 10px;
  margin-bottom: 10px;
}
.gl-step {
  color: var(--accent-ink);
  font-family: "Iowan Old Style", "Palatino Linotype", Georgia, serif;
  font-size: 1.05rem;
  font-style: italic;
}
.gl-section-title strong {
  font-size: 0.95rem;
}
.gl-hint {
  margin: 6px 0 0;
  color: var(--muted);
  font-size: 0.84rem;
}
.gl-note {
  margin-top: 16px;
  padding: 11px 13px;
  border: 1px solid var(--line);
  border-radius: var(--radius);
  background: var(--surface);
  color: var(--muted);
  font-size: 0.8rem;
  overflow-wrap: anywhere;
}
.gl-note.is-ready {
  border-color: var(--ok);
  color: var(--ok);
}
.gl-note.is-missing {
  border-color: var(--accent-ink);
  background: var(--accent-soft);
  color: var(--accent-ink);
}
.gl-viewport-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  min-height: 42px;
  padding: 8px 12px;
  border: 1px solid var(--ink);
  border-bottom: 0;
  border-radius: var(--radius) var(--radius) 0 0;
  background: var(--surface);
}
.gl-viewport-label {
  font-size: 0.82rem;
  font-weight: 700;
}
.gl-viewport-meta {
  color: var(--muted);
  font-size: 0.78rem;
}
.gl-result-sub {
  margin: 14px 0 4px;
  font-size: 0.88rem;
  font-weight: 700;
}
.stSelectbox label,
.stRadio label,
.stFileUploader label,
.stCheckbox label {
  color: var(--ink) !important;
  font-size: 0.82rem !important;
  font-weight: 650 !important;
}
.stSelectbox [data-baseweb="select"] > div,
.stTextInput input {
  background: var(--surface) !important;
  border-color: var(--line) !important;
  border-radius: var(--radius) !important;
  color: var(--ink) !important;
}
.stButton > button {
  min-height: 42px;
  border-radius: var(--radius);
  border: 1px solid var(--ink);
  background: var(--surface);
  color: var(--ink);
  font-weight: 700;
  font-size: 0.86rem;
}
.stButton > button[kind="primary"] {
  background: var(--ink);
  color: var(--surface);
}
.stButton > button:hover {
  border-color: var(--accent-ink);
  color: var(--accent-ink);
  background: var(--accent-soft);
}
.stButton > button[kind="primary"]:hover {
  background: var(--ink-soft);
  color: var(--surface);
}
.stAlert {
  border-radius: var(--radius);
  font-size: 0.86rem;
}
[data-testid="stMetricValue"] {
  font-family: "Iowan Old Style", "Palatino Linotype", Georgia, serif;
  color: var(--ink);
}
[data-testid="stMetricLabel"] {
  color: var(--muted);
  font-size: 0.78rem;
}
[data-testid="stProgress"] > div > div {
  background: var(--accent);
}
[data-testid="stFileUploaderDropzone"] {
  border: 1px dashed var(--ink);
  border-radius: var(--radius);
  background: var(--surface);
}
[data-testid="stVideo"] video {
  border: 1px solid var(--ink);
  border-radius: var(--radius);
  background: var(--media);
}
.stDataFrame {
  border: 1px solid var(--line);
  border-radius: var(--radius);
  background: var(--surface);
}
.gl-footer {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  gap: 8px 24px;
  margin-top: 36px;
  padding-top: 18px;
  border-top: 1px solid var(--ink);
  color: var(--muted);
  font-size: 0.78rem;
}
.gl-footer p { margin: 0; }
.gl-footer code { color: var(--ink); }
@media (max-width: 900px) {
  .gl-bar { margin-bottom: 28px; }
  .gl-masthead h1 { font-size: clamp(2.4rem, 10vw, 4rem); }
}
</style>
"""

TRANSLATIONS = {
    "start": "Mulai kamera",
    "stop": "Hentikan kamera",
    "select_device": "Pilih perangkat",
    "media_api_not_available": "Browser tidak mendukung akses kamera.",
    "device_ask_permission": "Izinkan browser mengakses kamera.",
    "device_not_available": "Kamera tidak ditemukan.",
    "device_access_denied": "Izin kamera ditolak.",
    "turn_camera_on": "Nyalakan kamera",
    "turn_camera_off": "Matikan kamera",
    "select_camera": "Pilih kamera",
    "select_microphone": "Pilih mikrofon",
    "mute_microphone": "Bisukan mikrofon",
    "unmute_microphone": "Aktifkan mikrofon",
}


def _inject_styles() -> None:
    st.markdown(STYLE, unsafe_allow_html=True)


def _show_prediction(
    label: str, confidence: float, top5: list[dict], caption: str
) -> None:
    columns = st.columns(3)
    columns[0].metric("Prediksi", label)
    columns[1].metric("Keyakinan", f"{confidence * 100:.1f}%")
    columns[2].metric("Kandidat", str(len(top5)))
    st.progress(max(0.0, min(1.0, confidence)))
    st.caption(caption)
    if top5:
        st.markdown(
            '<div class="gl-result-sub">Lima probabilitas tertinggi</div>',
            unsafe_allow_html=True,
        )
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


def _render_camera(model_id: str, seed: int, mirror_camera: bool) -> None:
    st.markdown(
        '<div class="gl-viewport-head"><span class="gl-viewport-label">Pratinjau kamera</span>'
        f'<span class="gl-viewport-meta">{html.escape(model_id.upper())} · seed {seed}</span></div>',
        unsafe_allow_html=True,
    )
    camera_col, result_col = st.columns([0.95, 1.2], gap="large")
    with camera_col:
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
            if mirror_camera:
                display = cv2.flip(image, 1)
                return av.VideoFrame.from_ndarray(display, format="bgr24")
            return frame

        context = webrtc_streamer(
            key=(f"camera-{model_id}-{seed}-{'mirror' if mirror_camera else 'normal'}"),
            video_frame_callback=video_frame_callback,
            rtc_configuration={
                "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
            },
            media_stream_constraints={
                "video": {"facingMode": "user"},
                "audio": False,
            },
            video_html_attrs={
                "autoPlay": True,
                "playsInline": True,
                "muted": True,
                "controls": False,
                "style": {
                    "width": "100%",
                    "maxWidth": "320px",
                    "height": "auto",
                    "display": "block",
                },
            },
            translations=TRANSLATIONS,
        )

    with result_col:
        status_box = st.empty()
        result_box = st.empty()

    if not context.state.playing:
        status_box.info("Klik Mulai kamera, lalu izinkan browser mengakses kamera.")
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
                            f"Prediksi langsung: {label} · {confidence * 100:.1f}%"
                        )
                        result_box.empty()
                        with result_box.container():
                            _show_prediction(
                                label,
                                confidence,
                                result.get("top5") or [],
                                f"{model_id.upper()} · seed {seed} · "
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
    model_id: str,
    seed: int,
    uploaded,
    video_extensions: list[str],
    max_upload_mb: int,
) -> None:
    if uploaded is None:
        st.info("Pilih video terlebih dahulu di panel pengaturan.")
        return
    st.video(uploaded)
    if not st.button("Analisis video", type="primary", key="analyze-video"):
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
    try:
        config = model_config()
    except InferenceError as exc:
        st.set_page_config(page_title="Gesture Lab", layout="wide")
        _inject_styles()
        st.error(str(exc))
        return

    site_name = config.get("site_name", "Gesture Lab")
    task_name = config.get("task_name", "Gesture recognition")
    st.set_page_config(
        page_title=f"{site_name} | Uji Model Gestur",
        page_icon="✋",
        layout="wide",
    )
    _inject_styles()

    choices = [
        {
            "id": model["id"],
            "name": model["name"],
            "description": model["description"],
            "seeds": model["seeds"],
        }
        for model in config["models"]
    ]
    catalog = model_catalog()
    device = str(inference_device()).upper()
    available_count = len([entry for entry in catalog if entry.get("available")])

    st.markdown(
        f"""
        <div class="gl-masthead">
          <div class="gl-bar">
            <span class="gl-brand"><span class="gl-brand-mark">✋</span>{html.escape(site_name)}</span>
            <span class="gl-runtime">
              <span class="gl-dot {"is-ready" if available_count else "is-missing"}"></span>
              {available_count} checkpoint siap · {device}
            </span>
          </div>
          <p class="gl-kicker">{html.escape(task_name)} · uji model lokal</p>
          <h1>Tunjukkan gestur, <em>baca hasilnya.</em></h1>
          <p class="gl-lede">Pilih model dan seed, lalu uji lewat kamera atau unggah video. Semua inference berjalan di perangkat ini.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not choices:
        st.error("Belum ada model di config.json.")
        return

    video_extensions = [
        str(extension).lower().lstrip(".") for extension in config["video_extensions"]
    ]
    max_upload_mb = int(config.get("max_upload_mb", 150))

    left, right = st.columns([1, 2.1], gap="large")
    with left:
        st.markdown(
            '<div class="gl-section-title"><span class="gl-step">01</span><strong>Model &amp; Seed</strong></div>',
            unsafe_allow_html=True,
        )
        model_ids = [choice["id"] for choice in choices]
        default_model = config.get("default_model", model_ids[0])
        model_index = (
            model_ids.index(default_model) if default_model in model_ids else 0
        )
        model_id = st.selectbox(
            "Model",
            options=model_ids,
            index=model_index,
            format_func=lambda value: next(
                (
                    f"{choice['name']} · {choice['description']}"
                    for choice in choices
                    if choice["id"] == value
                ),
                value,
            ),
            key="model-select",
        )
        selected_choice = next(choice for choice in choices if choice["id"] == model_id)
        seed_values = selected_choice["seeds"]
        default_seed = config.get("default_seed", seed_values[0])
        seed_index = (
            seed_values.index(default_seed) if default_seed in seed_values else 0
        )
        seed = st.selectbox(
            "Seed",
            options=seed_values,
            index=seed_index,
            key="seed-select",
        )
        st.markdown(
            '<div class="gl-section-title"><span class="gl-step">02</span><strong>Sumber gestur</strong></div>',
            unsafe_allow_html=True,
        )
        source_mode = st.radio(
            "Sumber gestur",
            options=["Kamera", "Unggah video"],
            horizontal=True,
            label_visibility="collapsed",
            key="source-mode",
        )
        uploaded = None
        mirror_camera = True
        if source_mode == "Kamera":
            mirror_camera = st.checkbox(
                "Balik tampilan kamera (mirror)",
                value=True,
                key="mirror-camera",
            )
            st.markdown(
                '<p class="gl-hint">Izinkan browser memakai kamera. Frame diproses lokal dan tidak direkam.</p>',
                unsafe_allow_html=True,
            )
        else:
            uploaded = st.file_uploader(
                f"Unggah video (maksimal {max_upload_mb} MB)",
                type=video_extensions,
                accept_multiple_files=False,
                key="video-upload",
            )
            st.markdown(
                f'<p class="gl-hint">Format: {", ".join(extension.upper() for extension in video_extensions)} · maksimal {max_upload_mb} MB</p>',
                unsafe_allow_html=True,
            )

        selected_entry = next(
            (
                entry
                for entry in catalog
                if entry["architecture"] == model_id and entry["seed"] == seed
            ),
            None,
        )
        if selected_entry and selected_entry.get("available"):
            if selected_entry.get("source") == "huggingface" and not selected_entry.get(
                "downloaded"
            ):
                note = (
                    f"{selected_choice['name']} seed {seed} siap diuji. "
                    "Checkpoint akan diunduh dari Hugging Face saat pertama dipakai."
                )
            else:
                note = f"{selected_choice['name']} seed {seed} siap diuji."
            note_class = "is-ready"
        else:
            path = selected_entry.get("path", "models") if selected_entry else "models"
            note = (
                f"Checkpoint {selected_choice['name']} seed {seed} belum ada. "
                f"Letakkan file di {path}."
            )
            note_class = "is-missing"
        st.markdown(
            f'<div class="gl-note {note_class}">{html.escape(note)}</div>',
            unsafe_allow_html=True,
        )

    with right:
        if source_mode == "Kamera":
            _render_camera(model_id, int(seed), mirror_camera)
        else:
            _render_upload(
                model_id,
                int(seed),
                uploaded,
                video_extensions,
                max_upload_mb,
            )

    st.markdown(
        f"""
        <div class="gl-footer">
          <p>Model berjalan lokal dengan Python, MediaPipe, dan PyTorch {html.escape(device)}.</p>
          <p>Atur model dan checkpoint di <code>config.json</code>.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
