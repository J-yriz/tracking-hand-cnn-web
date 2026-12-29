# Model files

Place trained checkpoint files in this directory when using local checkpoints.
The default GRU and LSTM entries use Hugging Face (`fjriz/cnn1d-gru` and
`fjriz/cnn1d-lstm`) and download `final_model_<seed>.pt` into
`models/huggingface/` on first use; that cache is ignored by Git. Minimal model
code is under `../model-code/` and the shared MediaPipe asset is
`../model-code/hand_landmarker.task`.

When `source` is `local`, the default `config.json` maps checkpoints like this:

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

Use each model's matching `final_model.pt` and save it with the matching seed
name. For example, copy `results/GRU/output/seed42/final_model.pt` to
`website/models/gru/seed_42.pt`. Do not rename a checkpoint to a different
architecture or seed. Checkpoint files and MediaPipe assets are ignored by Git.

To add or rename a model, edit `../config.json`. Update its `id`, display name,
supported architecture (`gru` or `lstm`), code path, asset path, and seed list.
The checkpoint pattern defaults to `models/{model_id}/seed_{seed}.pt`. To use a
different folder layout, change `checkpoint_pattern`; `{model_id}`,
`{architecture}`, and `{seed}` are available placeholders. Paths resolve relative
to the `website/` folder unless absolute.
