# Templates

HTML templates rendered by Flask.

- `index.html` is the single-page interface for selecting a model and seed, using the webcam, uploading a video, and viewing predictions.

Site title, task label, and class count are injected from `../config.json`.
Dynamic model choices and seed buttons are rendered by `../static/app.js` from
the `/api/models` response.
