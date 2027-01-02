# Development

Install the app as the [README](../README.md#run-locally) describes, and run all commands from the repository root.

## Where things are

```text
frontend/       The page, recognition in the browser, and its tests
backend/        Flask API, the earlier server version (see API.md)
backend_tests/  Tests of the transcript sessions
ml/             Data, training, evaluation, and export. ml/browser has the earlier classifier in JavaScript
reports/        Saved measurements, and how to repeat them
scripts/        Chrome check, smoke test, and word evaluation
```

## Tests

| Command | Needs | Covers |
| --- | --- | --- |
| `node --test frontend/tests/*.test.cjs` | Node.js 22 | Page logic, the sequence model against Python, and numbers on the page and in the README against the reports |
| `node scripts/browser_check.mjs` | Chrome | The real page: samples, layout, keyboard, fake camera, no requests while it is on |
| `python -m pytest backend/tests backend_tests ml/tests` | `requirements.txt`, pytest | API, classifier, data pipeline |
| The same, with PyTorch and PyAV | also `ml/requirements-train.txt` and `ml/requirements-data.txt` | Sequence model and video reading |
| `python scripts/smoke_test.py` | the app on port 5001 | The running server |

GitHub Actions runs all of them on every pull request and on `main`, and the smoke test runs against the Docker image. Two tests always skip there because they need the datasets, which are not in Git:

- `test_saved_model_separates_held_out_letters` in `ml/tests/test_asl_model.py`
- the comparison on real clips in `frontend/tests/sequence-parity.test.cjs`

Both models are also compared with Python on small committed fixtures, which always run.

## Changing the page

- There is no build step. Reload to see a change.
- **Raise `v` on every script and the stylesheet in `frontend/index.html`** when any of them, a model, the word list, or the samples change. Otherwise browsers mix new files with cached ones.
- Measured numbers name their report in `data-report`. Numbers in the README are listed in `frontend/tests/readme.test.cjs`. Change the report first.
- Do not upgrade MediaPipe before reading [its notes](../frontend/vendor/mediapipe/README.md): later releases send usage data.

## Models and data

Each report ends with the commands that produced it: [data](../reports/fingerspelling-data/README.md), [sequence model](../reports/sequence-model/README.md), [words](../reports/word-building/README.md), and the earlier classifier's [hand detection](../reports/hand-detection/README.md). Choose settings on validation data only. Never commit dataset images, videos, or landmarks.

The earlier classifier can be tried without the page: `.venv/bin/python -m ml.asl_model webcam`.

## Deployment

- **GitHub Pages:** `.github/workflows/pages.yml` publishes `frontend/` when it changes on `main`.
- **Render:** `render.yaml` and `Dockerfile` run Flask with the same page. Pushes to `main` redeploy it. For your own copy, choose **New → Blueprint** in Render and select the repository.

## Problems

| Problem | Try |
| --- | --- |
| A package does not install | Use Python 3.12 or newer, in a new `.venv` |
| Port already in use | `run.py --port 5002`. macOS often uses 5000 itself |
| Camera does not start | Open the page from `localhost` or HTTPS, and allow the camera in the browser and the system |
| "WebGL is off" | Turn on graphics acceleration, or use another browser. Samples still work |
| Page opened as a file does nothing | Serve it. Browsers block its files on `file://` |
| `/api/health` returns 503 | Read its `error`. The files `ml/artifacts/asl_alphabet.joblib` and `ml/data/models/hand_landmarker.task` must exist |
