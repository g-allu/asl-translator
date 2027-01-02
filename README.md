# ASL Translator

A web app that turns American Sign Language fingerspelling into English text using a webcam. Hold up a letter, and the app recognizes the handshape in real time so you can build, edit, and export a transcript. Recognition runs entirely in your browser: **camera video never leaves your device.**

**Live demo:** https://g-allu.github.io/asl-translator/

The same page also runs on [Render](https://asl-translator-3ysg.onrender.com) with the original Flask API. The first visit there may take about a minute while the free server wakes up.

Built by Group 8 for CSCE 3444 Software Engineering, Fall 2026.

## Features

- **Live recognition** of 24 static ASL letters (A–Y except J) with a confidence score
- **Hand skeleton** drawn over the video, so you can see what the model sees
- **Steady results:** a letter must win a short vote across several frames, so one blurry frame does not change it
- **Transcript editing:** add a letter or space, delete the last character, clear the text, or reset the session
- **Export:** copy the transcript or download it as a TXT file, with character and word counts
- **Responsive and accessible** layout with keyboard navigation, screen-reader status updates, and clear camera error messages

The page loads every file from its own site. A content security policy blocks connections to other hosts, and an automated Chrome check confirms that no request is made while the camera is on.

## How It Works

1. The page reads up to 15 webcam frames per second.
2. MediaPipe Hand Landmarker, compiled to WebAssembly, finds the hand and its 21 landmarks. If no hand is found, it tries again with a black border around the frame, or with the border and the colors replaced by a dark-to-light range of skin tones.
3. A JavaScript port of the trained scikit-learn SVM classifies the handshape, and low-confidence results are reported as uncertain.
4. The page combines recent results, then shows the letter for the user to add to the transcript.

| Part | Technology |
| --- | --- |
| Frontend | HTML, CSS, JavaScript (no framework or build step) |
| Recognition in the browser | MediaPipe Tasks Vision (WebAssembly), SVM in JavaScript |
| Training and evaluation | Python, MediaPipe, scikit-learn |
| API | Python, Flask |
| Deployment | GitHub Pages; Docker, Gunicorn, Render |
| Testing | pytest, Node.js test runner, GitHub Actions |

## Model Accuracy

Measured on 1,004 held-out dataset images:

| Metric | Result |
| --- | --- |
| Precision of accepted letters | 98.0% |
| Recall when a hand is detected | 95.0% |
| Recall over all images, including missed hands | 80.0% |

The browser and Python versions made the same decision on all 1,004 images ([report](reports/hand-detection/test-split.json)).

Of the 159 images without a detected hand, 149 are line drawings rather than photos. On the 855 photos alone, recall is 93.9%. The [hand detection report](reports/hand-detection/README.md) explains why hands are missed, what was tried, and what it costs.

These are dataset results, not live webcam accuracy, which depends on lighting, camera, and hand position. Some images are edited copies of the same photos and can be in both the training and test sets, so results on new people are likely lower.

### Next: whole words

A second model reads fluent spelling, including J and Z, from hand movement. On 4,419 recorded clips from 15 signers it had never seen, it makes 9.4% character errors. Its JavaScript version and weights are in the repository, but the page does not use it yet. The [sequence model report](reports/sequence-model/README.md) has the comparison with the current model and its limits.

## Run Locally

You need Python 3.12 or newer and a webcam. The trained model is included in the repository.

```bash
git clone https://github.com/g-allu/asl-translator.git
cd asl-translator
```

**macOS / Linux**

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run.py --port 5001
```

**Windows**

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe run.py --port 5001
```

Open http://localhost:5001, click **Start Camera**, and allow camera access. Hold one hand steady in view, then click **Add Letter** when the letter appears. Press **Ctrl+C** in the terminal to stop the app.

The page itself needs no Python. Any static file server works, for example `python3 -m http.server --directory frontend 5001`.

## Tests

```bash
.venv/bin/python -m pip install pytest
.venv/bin/python -m pytest backend/tests backend_tests ml/tests -q
node --test frontend/tests/*.test.cjs
node scripts/browser_check.mjs    # Opens the page in headless Chrome with a fake camera
```

There are 88 Python tests and 91 frontend tests. Some model tests are skipped when the training dataset is not present. GitHub Actions runs the main [frontend suites](https://github.com/g-allu/asl-translator/actions) when frontend files change.

### Updating the browser model

After retraining, export the model again. This needs the training dataset cache, because it also refreshes the fixture that compares JavaScript with Python:

```bash
.venv/bin/python -m ml.export_browser_model --fixture
.venv/bin/python -m ml.evaluate_browser    # Runs the validation images through headless Chrome
```

Then raise the `v` number on the three script tags at the end of `frontend/index.html`, so browsers do not mix the new model with cached files.

## Project Structure

```text
frontend/       Web interface, browser recognition, and tests
backend/        Flask API and model service
backend_tests/  Transcript session tests
ml/             Model training, evaluation, and saved model
reports/        Saved measurements
scripts/        Smoke test and headless browser check
run.py          Starts the app
```

## Deployment

The static page is published to GitHub Pages by `.github/workflows/pages.yml` when `frontend/` changes on `main`.

The app also runs as a Docker web service on Render's free tier, configured by `Dockerfile` and `render.yaml`. Pushes to `main` redeploy it automatically. To deploy your own copy, choose **New → Blueprint** in Render, select the repository, and click **Apply**.

## Limitations

- J and Z are not supported because they require motion, and the model reads one frame at a time.
- It recognizes individual fingerspelled letters, not full ASL words or grammar.
- Only one hand can be in view.
- The browser needs WebGL 2 and WebAssembly SIMD, which current versions of Chrome, Edge, Firefox, and Safari support.

## Team

| Member | Role |
| --- | --- |
| Gnaneswar | Team lead |
| Tanya | Frontend developer |
| Sajol Kumar | Backend developer |

[Project board](https://github.com/users/g-allu/projects/2)
