# Model code

Place compatible `tracking-hand-cnn` code checkouts here, matching the
`code_path` values in `../config.json`.

Default layout:

```text
model-code/
├── gru/
│   └── models/hand_landmarker.task
└── lstm/
    └── models/hand_landmarker.task
```

Each checkout must provide `src/inference/predictor.py`, `src/features/`, and
the MediaPipe `.task` asset configured through `model_asset`. Hugging Face
sources only download checkpoints; model code and `.task` assets still come from
these checkouts. For the original monorepo layout, change `code_path` in
`../config.json` to `../gru` and `../lstm` instead of placing code here.

Code checkouts are ignored by Git; only this README is tracked.
