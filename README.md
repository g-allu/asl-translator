# ASL Translator

A web page that reads American Sign Language fingerspelling from a webcam and turns it into words. Letters appear as you sign, with word suggestions and text you can edit, copy, and download. It reads fingerspelling only, not full ASL. Recognition runs entirely in your browser: **camera video never leaves your device.**

**Live demo:** https://g-allu.github.io/asl-translator/

The same page also runs on [Render](https://asl-translator-3ysg.onrender.com) with the original Flask API. The first visit there may take about a minute while the free server wakes up.

Built by Group 8 for CSCE 3444 Software Engineering, Fall 2026.

## Features

- **Continuous reading** of A to Z, including J, Z, and double letters, with no click per letter. Numbers and symbols are a separate setting
- **Word suggestions** from 30,000 English words. Text never changes unless you choose one
- **Samples** that play recorded hand points through the same model, so the page works without a camera
- **Easy corrections:** unsure letters are marked, and Undo takes back any change
- **Hand skeleton** over the video, so you can see what the model sees
- **Accessible and responsive:** keyboard use, screen-reader messages, and WCAG AA contrast, with automated checks

The page loads every file from its own site. A content security policy blocks connections to other hosts, and an automated Chrome check confirms that no request is made while the camera is on.

## How It Works

1. The page reads up to 15 webcam frames per second.
2. MediaPipe Hand Landmarker, compiled to WebAssembly, finds the hand and its 21 landmarks. If no hand is found, it tries again with a black border around the frame, or with other colors.
3. A small causal network (convolutions and GRU layers, trained with CTC) reads the shape and movement of the hand frame by frame and writes characters. It runs in plain JavaScript.
4. Pauses become spaces, and suggestions rank words by how common they are and by which letters the model tends to mix up.

| Part | Technology |
| --- | --- |
| Frontend | HTML, CSS, JavaScript (no framework or build step) |
| Recognition in the browser | MediaPipe Tasks Vision (WebAssembly), sequence model in JavaScript |
| Training and evaluation | Python, PyTorch, MediaPipe, scikit-learn |
| API | Python, Flask, with the earlier 24-letter classifier |
| Deployment | GitHub Pages; Docker, Gunicorn, Render |
| Testing | pytest, Node.js test runner, headless Chrome, GitHub Actions |

## Accuracy

Character error rate on 4,419 recorded clips of fluent spelling from 15 signers the model had never seen. Lower is better.

| On the 24 letters both models know | Error |
| --- | --- |
| Earlier 24-letter classifier with the old page's voting rule | 89.8% |
| The same classifier, voting rule tuned for fluent spelling | 53.8% |
| **Sequence model, the one the page uses** | **8.5%** |

For this comparison the sequence model could choose any character, and only the 24 shared letters were counted. The page's default of A to Z and space was measured on validation clips of names and places: 11.9%. With all characters, the error is 9.4%. On slow, held letters the two models are about equal. In validation clips of names and places, 45% of words are right at once, and 58% when the right suggestion is picked.

These are results on phone videos and photos, not live webcams. Reports: [sequence model](reports/sequence-model/README.md), [word building and the page](reports/word-building/README.md), [hand detection](reports/hand-detection/README.md), [data](reports/fingerspelling-data/README.md).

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

Open http://localhost:5001, then click **Play sample**, or **Start camera** and allow camera access. Show one hand and spell. Lower your hand between words. Press **Ctrl+C** in the terminal to stop the app.

The page itself needs no Python. Any static file server works, for example `python3 -m http.server --directory frontend 5001`.

## Tests

```bash
.venv/bin/python -m pip install pytest
.venv/bin/python -m pytest backend/tests backend_tests ml/tests -q
node --test frontend/tests/*.test.cjs
node scripts/browser_check.mjs    # Spells the samples in headless Chrome and starts a fake camera
```

There are 106 Python tests and 90 frontend tests. 16 of the Python tests need the packages in `ml/requirements-train.txt`, and a few tests need the dataset. They are skipped otherwise. GitHub Actions runs the [frontend suites](https://github.com/g-allu/asl-translator/actions) when frontend files change.

### Changing the page

Raise the `v` number on every script and the stylesheet in `frontend/index.html` when a script, the model, the word list, or the samples change, so browsers do not mix new and cached files. How each file is made is in the reports above.

## Project Structure

```text
frontend/       Web interface, browser recognition, and tests
backend/        Flask API and model service
backend_tests/  Transcript session tests
ml/             Model training, evaluation, and the earlier letter classifier
reports/        Saved measurements
scripts/        Smoke test and headless browser check
run.py          Starts the app
```

## Deployment

The static page is published to GitHub Pages by `.github/workflows/pages.yml` when `frontend/` changes on `main`.

The app also runs as a Docker web service on Render's free tier, configured by `Dockerfile` and `render.yaml`. Pushes to `main` redeploy it automatically. To deploy your own copy, choose **New → Blueprint** in Render, select the repository, and click **Apply**.

## Limitations

- It reads fingerspelling, not full ASL signs or grammar.
- Live webcam accuracy has not been measured, and there are too few left-handed test clips to say how well it reads left-handed signers.
- A hand that rests in view can add a stray letter, and spaces are missed when signers do not pause.
- Suggestions come from an English word list, which lacks many names.
- Only one hand can be in view.
- The browser needs WebGL 2 and WebAssembly SIMD, which current versions of Chrome, Edge, Firefox, and Safari support.

## Data and Licenses

Training and test data: [FSboard](https://www.kaggle.com/datasets/googleai/fsboard) by Georg et al. (CC BY 4.0) and [SigNN](https://www.kaggle.com/datasets/signnteam/asl-sign-language-alphabet-videos-j-z) (CC0). Word list: [SymSpell, Google Books Ngram, and SCOWL](frontend/words/README.md). Samples: [FSboard, as hand points](frontend/samples/README.md). Typeface: Atkinson Hyperlegible Next ([OFL](frontend/fonts/OFL.txt)).

## Team

| Member | Role |
| --- | --- |
| Gnaneswar | Team lead |
| Tanya | Frontend developer |
| Sajol Kumar | Backend developer |

[Project board](https://github.com/users/g-allu/projects/2)
