# Model code

This directory contains the minimal inference code copied from the compatible
`tracking-hand-cnn` implementations used by `../config.json`.

```text
model-code/
├── gru/src/
│   ├── features/
│   ├── inference/predictor.py
│   ├── models/
│   └── utils/checkpoint.py
├── lstm/src/
│   ├── features/
│   ├── inference/
│   ├── models/
│   └── utils/checkpoint.py
└── hand_landmarker.task
```

- `gru/src` and `lstm/src` provide checkpoint loading, model definitions,
  landmark normalization, MediaPipe extraction, hand selection, and temporal
  window buffering.
- `hand_landmarker.task` is the shared MediaPipe asset configured through
  `model_asset` as `../hand_landmarker.task` relative to each `code_path`.

Hugging Face supplies checkpoint weights only. To use another
`tracking-hand-cnn` checkout, update `code_path` and `model_asset` in
`../config.json`. The task asset must be present in the deployed repository.
