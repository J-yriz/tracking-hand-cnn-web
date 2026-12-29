# LSTM checkpoints

Place compatible LSTM checkpoint files in this directory. With the default
`checkpoint_pattern` in `../../config.json`, expected names are:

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
