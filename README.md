# ASL Translator

A web app that turns American Sign Language fingerspelling into English text using a webcam. Hold up a letter, and the app recognizes the handshape in real time so you can build, edit, and export a transcript.

**Live demo:** https://asl-translator-3ysg.onrender.com (the first visit may take about a minute while the free server wakes up)

Built by Group 8 for CSCE 3444 Software Engineering, Fall 2026.

## Features

- **Live recognition** of 24 static ASL letters (A–Y except J) with a confidence score
- **Steady results:** a letter must win a short vote across several frames, so one blurry frame does not change it
- **Transcript editing:** add a letter or space, delete the last character, clear the text, or reset the session
- **Export:** copy the transcript or download it as a TXT file, with character and word counts
- **Responsive and accessible** layout with keyboard navigation, screen-reader status updates, and clear camera error messages

Camera frames are processed in memory and are not saved.

## How It Works

1. The browser captures webcam frames and sends about five per second to the Flask API.
2. MediaPipe finds the hand and extracts its landmarks.
3. A scikit-learn SVM classifies the handshape, and low-confidence results are reported as uncertain.
4. The browser combines recent results, then shows the letter for the user to add to the transcript.

| Part | Technology |
| --- | --- |
| Frontend | HTML, CSS, JavaScript |
| Backend | Python, Flask |
| Recognition | MediaPipe, scikit-learn, OpenCV |
| Deployment | Docker, Gunicorn, Render |
| Testing | pytest, Node.js test runner, GitHub Actions |

## Model Accuracy

Measured on 1,004 held-out dataset images:

| Metric | Result |
| --- | --- |
| Precision of accepted letters | 98.0% |
| Recall when a hand is detected | 95.3% |
| Recall over all images, including missed hands | 78.2% |

These are dataset results, not live webcam accuracy, which depends on lighting, camera, and hand position.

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

## Tests

```bash
.venv/bin/python -m pip install pytest
.venv/bin/python -m pytest backend/tests backend_tests ml/tests -q
node --test frontend/tests/*.test.cjs
```

There are 55 Python tests and 59 frontend tests. Some model tests are skipped when the training dataset is not present. GitHub Actions runs the main [frontend suites](https://github.com/g-allu/asl-translator/actions) when frontend files change.

## Project Structure

```text
frontend/       Web interface and its tests
backend/        Flask API and model service
backend_tests/  Transcript session tests
ml/             Model training, evaluation, and saved model
scripts/        Smoke test for a running app
run.py          Starts the app
```

## Deployment

The app runs as a Docker web service on Render's free tier, configured by `Dockerfile` and `render.yaml`. Pushes to `main` redeploy it automatically. To deploy your own copy, choose **New → Blueprint** in Render, select the repository, and click **Apply**.

## Limitations

- J and Z are not supported because they require motion, and the model reads one frame at a time.
- It recognizes individual fingerspelled letters, not full ASL words or grammar.
- Only one hand can be in view.

## Team

| Member | Role |
| --- | --- |
| Gnaneswar | Team lead |
| Tanya | Frontend developer |
| Sajol Kumar | Backend developer |

[Project board](https://github.com/users/g-allu/projects/2)
