# LSTM checkpoints

The default `../../config.json` uses the public Hugging Face repository
`fjriz/cnn1d-lstm` and caches its `final_model_<seed>.pt` files under
`../huggingface/` on first use. To use local files instead, set `"source":
"local"` for the LSTM model and place compatible LSTM checkpoint files here.

With the default local `checkpoint_pattern`, expected names are:

```text
models/lstm/
├── seed_42.pt
├── seed_45.pt
└── seed_49.pt
```

Copy each matching `final_model.pt` from its seed run. Do not rename a checkpoint
from another architecture or seed. Update `seeds` or `checkpoint_pattern` in
`../../config.json` if this deployment uses different seeds or filenames.
Checkpoint files are ignored by Git.
