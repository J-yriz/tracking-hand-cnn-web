# Tests

Automated checks for the Flask routes and configuration loader.

- `test_app.py` covers homepage rendering, model catalog responses, external configuration paths, validation errors, upload extension rules, and upload size limits.

Run from the `website/` folder:

```bash
python -m unittest discover -s tests -v
```

Tests mock model analysis and do not require real checkpoints, a camera, or model
code checkouts.
