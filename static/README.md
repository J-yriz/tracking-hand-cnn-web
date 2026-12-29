# Static assets

Frontend files served directly by Flask.

- `app.js` handles model and seed selection, camera sessions, video uploads, API requests, and prediction rendering.
- `app.css` contains the responsive layout, color tokens, component styles, and focus/status states.

Keep UI behavior in `app.js` and presentation in `app.css`. Model names, seeds,
upload limits, and file extensions come from `/api/models`; do not hardcode
deployment-specific model settings here.
