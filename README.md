# ASL Translator

[![Tests](https://github.com/g-allu/asl-translator/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/g-allu/asl-translator/actions/workflows/tests.yml)

A web page that reads American Sign Language fingerspelling from a webcam and turns it into words. Everything runs in the browser: **camera video never leaves your device.** It reads fingerspelling only, not full ASL.

**[Try it live](https://g-allu.github.io/asl-translator/).** No camera needed: click **Play sample**.

![The page plays a recorded hand as a moving skeleton. Letters appear as they are signed: COLLEGE STATION TOXAS. Choosing the suggestion TEXAS corrects the last word.](docs/demo.gif)

*A recorded sample, read live by the same model the camera uses. It includes a real misread, fixed with a suggestion.*

- **A to Z, including J, Z, and double letters**, with no click per letter
- **Word suggestions** from 30,000 English words. Text never changes unless you choose one
- **Undo, edit, copy, and download**, by mouse or keyboard
- **Measured on people the model had never seen**, with the failures written down

## Results

Character error rate (letters read wrong, missed, or added) on 4,419 recorded clips of fluent spelling from 15 unseen signers. Lower is better.

| On the 24 letters both models know | Error |
| --- | --- |
| Before: one frame at a time, with the old page's voting rule | 89.8% |
| The same model, voting rule tuned for fluent spelling | 53.8% |
| **Now: sequence model** | **8.5%** |

- The old rule was made for holding one letter at a time, so the tuned rule is the fairer comparison. On slow, held letters the two models are about equal. That check is made up from still photos, some of which may be near copies across training and test.
- With J, Z, digits, symbols, and spaces, the error is 9.4%. Single signers range from 1.75% to 30.1% on the 24 letters.
- In validation clips of names and places, 45% of words are right at once, and 58% when the right suggestion is picked.
- On an Apple M4, with recorded videos as the camera, the page reads 14.6 frames per second (its limit is 15). The sequence model takes a median of 4.5 ms per frame.

Except for the held letters, these are results on phone recordings. **Nobody has measured live webcams yet.** Methods and raw numbers: [sequence model](reports/sequence-model/README.md), [words and page](reports/word-building/README.md), [hand detection](reports/hand-detection/README.md), [data](reports/fingerspelling-data/README.md), [first browser version](reports/browser-recognition/README.md).

## How It Works

```mermaid
flowchart LR
  camera["Webcam<br>up to 15 frames<br>per second"] --> hand["MediaPipe<br>21 hand points"]
  hand --> model["Sequence model<br>in JavaScript"]
  sample["Sample<br>recorded<br>hand points"] --> model
  training["Offline, in Python<br>videos to points,<br>CTC training"] -. "4.32 MB file" .-> model
  model --> words["Word builder<br>spaces,<br>suggestions, undo"]
  words --> text["Your text"]
```

Everything except training runs in the browser. The sequence model has 4 causal convolutions and 2 GRU layers. It only looks back, so it can write each letter as it is signed. CTC training needs the text of a clip, not the time of each letter.

| Part | Technology |
| --- | --- |
| Page | HTML, CSS, and JavaScript, with no framework or build step |
| Recognition | MediaPipe (WebAssembly) and a sequence model in plain JavaScript |
| Training | Python, PyTorch, MediaPipe, scikit-learn |
| Earlier server version | Flask API with the 24-letter classifier, Docker |
| Hosting | GitHub Pages; [Render](https://asl-translator-3ysg.onrender.com) serves the same page with the Flask API (slow to wake up) |

## Engineering Decisions

**Recognition in the browser, not on a server.** The first version sent webcam frames to Flask. Running the models in the page keeps video private, removes the server from the live path, and makes hosting free. The cost is a 24.3 MB first visit. A content security policy blocks other hosts, and a test in Chrome checks that nothing is requested while the camera is on. Another test checks that JavaScript and Python give the same output.

**A sequence model, not single frames.** J and Z are movements, and fluent spelling has no still frame per letter. Better voting over single frames was not enough: I tried 432 voting rules with the old classifier, and the best still got 53.8% wrong.

**Extracting the landmarks again.** FSboard's published hand landmarks keep only 23 of the 63 values per hand. Comparing them with the videos proved that most finger points cannot be recovered. I extracted 43,155 clips again with the same hand model and settings as the page, on 15 GitHub Actions machines.

**Splits by signer.** No FSboard signer is in two of the training, validation, and test sets, so the headline results are about new people. (SigNN does not name its signers, so it is not part of the test set.) All choices were made on validation clips, and the sequence model was scored on the test set once.

**What did not work**

- *Adding spaces from pauses:* 68.5% of spaces are found with or without the rule. Signers often do not pause between words.
- *Hiding uncertain letters:* requiring a confidence of 0.6 raised the error from 11.9% to 16.6%. Unsure letters are marked instead, and Undo takes them back.
- *Finding more hands:* contrast, brightness, and lower thresholds helped little. A skin-tinted retry was the best option, and raised recall on all test photos and drawings only from 78.2% to 80.0%.

## Limitations

- It does not read full ASL: no signs, grammar, or facial expressions.
- Live webcam accuracy has not been measured.
- Left-handed signers are unproven. Only 5 test clips are left-handed, and they went badly.
- Nobody has tried the page with a screen reader. Automated accessibility checks pass.
- A resting hand can add a stray letter, and only one hand can be in view.
- Suggestions are English words, so many names are missing.

## Run Locally

You need Python 3.12 or newer. The trained models are in the repository.

```bash
git clone https://github.com/g-allu/asl-translator.git
cd asl-translator
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run.py --port 5001
```

On Windows, use `py -3.12` instead of `python3.12`, and `.venv\Scripts\python.exe` instead of `.venv/bin/python`.

Open http://localhost:5001 and click **Play sample** or **Start camera**. The page alone needs no packages: `python3 -m http.server --directory frontend 5001`.

Run the tests (Node.js 22 or newer, and Chrome for the last one):

```bash
.venv/bin/python -m pip install pytest
.venv/bin/python -m pytest backend/tests backend_tests ml/tests -q
node --test frontend/tests/*.test.cjs
node scripts/browser_check.mjs
```

GitHub Actions runs all of these, plus the tests that need PyTorch and the Docker build. More: [development guide](docs/DEVELOPMENT.md), [Flask API](docs/API.md).

## Team and Contributions

This began as the Group 8 project for CSCE 3444 Software Engineering, Fall 2026. The team built a working app that recognized 24 letters through a Flask server ([pull requests 5 to 17](https://github.com/g-allu/asl-translator/pulls?q=is%3Apr+is%3Amerged), September to November). Recognition in the browser, the sequence model, and the current page came after the course, in January 2027 (pull requests 18 and later).

**Tanya**, frontend: designed and built the original web interface, with webcam controls, results, transcript editing, a phone layout, and accessibility. Added copy and download, the first automated frontend tests, the GitHub Actions workflow, and the smoke test. The current page, tests, and workflow still build on this code.

**Sajol Kumar**, backend: started the Flask backend and wrote its transcript API, separate transcripts for each browser with tests, and a saved translation history. The transcript API and its tests are still here. The history was removed in January 2027 because the page did not use it.

### My contributions (Gnaneswar Allu, team lead)

- **During the course:** trained the letter classifier, from 5 letters to all 24 static ones, and its voting over time. Connected the model, API, and page into one app, and deployed it with Docker on Render.
- **After the course:** moved recognition into the browser, studied and improved hand detection, built the fingerspelling dataset, trained and exported the sequence model, wrote its JavaScript version and the word suggestions, rebuilt the page around continuous reading, and measured each step.

## Data and Licenses

Training and test data: [FSboard](https://www.kaggle.com/datasets/googleai/fsboard) by Georg et al. ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), [SigNN](https://www.kaggle.com/datasets/signnteam/asl-sign-language-alphabet-videos-j-z) (CC0). The samples and the demo above are [FSboard clips converted to hand points](frontend/samples/README.md). Hand detection: [MediaPipe](frontend/vendor/mediapipe/README.md) (Apache 2.0). Words: [SymSpell, Google Books Ngram, and SCOWL](frontend/words/README.md). Typeface: [Atkinson Hyperlegible Next](frontend/fonts/OFL.txt) (OFL).

Gnaneswar Allu's code is under the [MIT License](LICENSE). Code that Tanya and Sajol Kumar wrote during the course remains theirs and is not covered. The third-party data, samples, models, word lists, and fonts above keep their own licenses.
