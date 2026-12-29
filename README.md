# Gesture Lab

Portable Flask interface for testing compatible `tracking-hand-cnn` checkpoints
through a webcam or uploaded video. Inference, camera frames, and uploads stay
local. The server uses CUDA when available and CPU otherwise.

## Folder map

- `models/`: checkpoint files, organized by model ID. See `models/README.md`.
- `models/gru/`: GRU checkpoints such as `seed_42.pt`. See `models/gru/README.md`.
- `models/lstm/`: LSTM checkpoints such as `seed_42.pt`. See `models/lstm/README.md`.
- `model-code/`: compatible `tracking-hand-cnn` code checkouts referenced by `code_path`. See `model-code/README.md`.
- `static/`: browser JavaScript and CSS. See `static/README.md`.
- `templates/`: Flask HTML templates. See `templates/README.md`.
- `tests/`: route and configuration tests. See `tests/README.md`.

Root files: `app.py` is the Flask server and Streamlit-aware entrypoint,
`streamlit_app.py` is the Streamlit entrypoint, `streamlit_ui.py` contains the
Streamlit interface, `inference.py` loads models and runs inference,
`config.json` is the model catalog, and `requirements.txt` lists Python
dependencies. Generated `__pycache__/` folders are untracked.

## Model files and code

`config.json` is the model catalog and setup file. Every path is resolved
relative to the directory containing `config.json` (the `website/` folder by
default). Default values expect model code inside `website/model-code/`:

```text
website/
├── config.json
├── models/
│   ├── gru/
│   └── lstm/
└── model-code/
    ├── gru/src/
    ├── lstm/src/
    └── hand_landmarker.task
```

Minimal inference code for GRU and LSTM plus the shared `hand_landmarker.task`
asset are committed under `model-code/` so Streamlit Cloud can run inference
without private checkouts.

For the original monorepo layout, change each `code_path` to `../gru` and
`../lstm`, or use absolute paths. `code_path` must point to a compatible
`tracking-hand-cnn` checkout containing `src/inference/predictor.py`,
`src/features/`, and its MediaPipe `.task` asset. The website imports the
checkpoint loader, feature preprocessing, temporal buffering, and extractor from
that checkout. Install its dependencies in the website's Python environment.

Each entry in `models` accepts:

- `id`: unique lowercase identifier used in requests and checkpoint paths.
- `name` and `description`: labels shown in the model selector.
- `architecture`: `gru` or `lstm`, matching the checkpoint implementation.
- `source`: `local` (default) or `huggingface`.
- `repo_id`, `revision`, and `checkpoint_pattern`: Hugging Face repository,
  optional branch/tag/commit (default `main`), and file pattern when `source` is
  `huggingface`. `checkpoint_pattern` supports `{model_id}`, `{architecture}`,
  `{seed}`, and `{repo_id}`.
- `code_path`: path to the matching `tracking-hand-cnn` code checkout.
- `model_asset`: MediaPipe `.task` path, relative to `code_path` (absolute
  paths and `../` are allowed).
- `seeds`: list of training seeds offered for that model.
- `inference`: optional model-specific overrides for global inference settings.

### Hugging Face checkpoints

Set `source` to `huggingface` to download checkpoints on first use. The default
config uses `fjriz/cnn1d-gru` for GRU and `fjriz/cnn1d-lstm` for LSTM. Example
for `https://huggingface.co/fjriz/cnn1d-gru`:

```json
{
  "id": "gru",
  "name": "GRU",
  "description": "CNN1D + GRU",
  "architecture": "gru",
  "source": "huggingface",
  "repo_id": "fjriz/cnn1d-gru",
  "revision": "main",
  "checkpoint_pattern": "final_model_{seed}.pt",
  "code_path": "model-code/gru",
  "model_asset": "../hand_landmarker.task",
  "seeds": [42, 45, 49]
}
```

Downloads are cached under `download_cache` (default `models/huggingface/`) and
ignored by Git. Public repositories need no token. For a private repository, set
the `HF_TOKEN` (or `HUGGING_FACE_HUB_TOKEN`) environment variable. Model code and
the MediaPipe `.task` asset are still required locally through `code_path` and
`model_asset`; Hugging Face only supplies checkpoint files.

Example `config.json`:

```json
{
  "site_name": "SIBI Gesture Lab",
  "task_name": "SIBI A-Z",
  "class_count": 26,
  "default_model": "gru",
  "default_seed": 42,
  "max_upload_mb": 150,
  "video_extensions": ["mp4", "mov", "avi", "mkv", "webm", "m4v"],
  "checkpoint_pattern": "models/{model_id}/seed_{seed}.pt",
  "download_cache": "models/huggingface",
  "models": [
    {
      "id": "gru",
      "name": "GRU",
      "description": "CNN1D + GRU",
      "architecture": "gru",
      "source": "huggingface",
      "repo_id": "fjriz/cnn1d-gru",
      "revision": "main",
      "checkpoint_pattern": "final_model_{seed}.pt",
      "code_path": "model-code/gru",
      "model_asset": "../hand_landmarker.task",
      "seeds": [42, 45, 49],
      "inference": {
        "hand_selection": "tracked",
        "hand_index": 0
      }
    }
  ],
  "inference": {
    "window_stride": 10,
    "prediction_smoothing_window": 1,
    "max_num_hands": 2,
    "min_hand_detection_confidence": 0.5,
    "min_hand_presence_confidence": 0.5,
    "min_tracking_confidence": 0.5
  }
}
```

## Checkpoints

Put checkpoints under `website/models/`. Default `checkpoint_pattern` expects:

```text
models/
├── gru/
│   ├── seed_42.pt
│   ├── seed_45.pt
│   └── seed_49.pt
└── lstm/
    ├── seed_42.pt
    ├── seed_45.pt
    └── seed_49.pt
```

Copy each matching `final_model.pt` from its architecture and seed run. Do not
rename checkpoints across architectures or seeds. `website/models/README.md`
has the same placement examples. Weight and `.task` files are git-ignored.

Change `checkpoint_pattern` for another layout. Available placeholders are
`{model_id}`, `{architecture}`, and `{seed}`. `GESTURE_CHECKPOINT_ROOT` remains
available as an override; it expects `<model_id>/seed_<seed>.pt`.

## Configuration

Edit `website/config.json`. It also controls default model and seed, site labels,
class count, upload size and extensions, hand selection, MediaPipe confidence,
temporal window stride, and prediction smoothing. Model-specific `inference`
settings override global `inference` values.

Set `GESTURE_CONFIG_PATH` to use a config file outside the website folder. Paths
inside that config resolve relative to its directory. Selectors, seed options,
checkpoint availability, and upload settings are built from the current catalog
when the page loads. No model names or seed lists are hardcoded in the interface.

Only GRU and LSTM checkpoint loaders are supported. A new architecture needs a
compatible code checkout and loader integration.

## Run

Use Python 3.11. Install `website/requirements.txt` and the dependencies required
by the selected model checkout, then start the server. From the `website/`
repository root:

```bash
python -m pip install -r requirements.txt
python app.py
```

From the parent monorepo, use `python website/app.py` instead.

For Streamlit Community Cloud, use the same `requirements.txt` and set the
Python version to **3.11** in **Advanced settings** (Python 3.14 is not supported
by `mediapipe==0.10.21` and `numpy==1.26.4`). Keep the main module as `app.py` or
set it to `streamlit_app.py`; both load the Streamlit interface. The Streamlit
version supports live webcam through `streamlit-webrtc` (with a public STUN
server for Community Cloud) and uploaded video. Run locally with:

```bash
streamlit run streamlit_app.py
```

Streamlit Cloud installs the system dependencies in `packages.txt` (`libgl1`,
`libglib2.0-0t64`, `libx11-6`) for OpenCV. The repository already includes the
minimal inference code and shared task asset under `model-code/`; Hugging Face
supplies checkpoint files only.

For CPU-only PyTorch, install the CPU wheel before the requirements file:

```bash
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r website/requirements.txt
```

Open `http://127.0.0.1:7860`. The server binds to localhost by default. Set
`PORT` to change its port.

## Test

From `website/`:

```bash
python -m unittest discover -s tests -v
```

From the parent monorepo, use `python -m unittest discover -s website/tests -v`.

Tests cover routes and configuration without requiring checkpoint loading or a
camera. Prediction requires matching checkpoint, code, and MediaPipe asset files.
