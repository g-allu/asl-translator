# Hand detection measurements

Measured on 2027-01-01 with an Apple M4 (16 GB), macOS, and headless Chrome 159.
These are dataset and fake-camera results. Nobody has measured live webcam accuracy yet.

## Why hands were missed

The study used training and validation images only (`study.json`).

| Images | Train | Train missed | Validation | Validation missed |
| --- | --- | --- | --- | --- |
| Drawings (no color) | 1,223 | 1,220 | 140 | 140 |
| Photos | 6,802 | 177 | 864 | 24 |

An image counts as a drawing when almost no pixel has color (see `is_drawing` in `ml/study_detection.py`). Looking at samples confirmed that these are pencil and ink drawings.

- **Most misses are drawings, not photos.** About one image in seven is a pencil or ink drawing, and MediaPipe finds almost none of them.
- **The missed photos**, in a sample of 48 checked by eye, mostly show hands whose color is unusual for skin: a dark hand on a strong orange background, gray or pale hands on pink, and overexposed hands. This is an observation, not a measurement.
- Drawings do not appear in front of a webcam, so nothing was tuned to detect them. They still count as failures in the overall recall.

## What was tried

Each option ran as a third attempt on the 201 missed photos, after the existing plain and padded attempts. False hands were counted on 197 validation photos with the hand painted out, where the existing attempts already reported 6.

| Third attempt | Hands found | Right letters | Wrong letters | False hands |
| --- | --- | --- | --- | --- |
| Skin tint, border 0.25 | 130 | 109 | 11 | 7 |
| **Skin tint, border 0.5 (chosen)** | 129 | 103 | 8 | 7 |
| Skin tint, no border | 106 | 78 | 13 | 6 |
| Larger border (1.0) | 97 | 74 | 10 | 9 |
| Blur | 65 | 51 | 6 | 8 |
| Detection confidence 0.2 | 59 | 48 | 4 | 8 |
| Brighter | 46 | 38 | 3 | 8 |
| Smaller border (0.25) | 43 | 37 | 3 | 10 |
| Gray | 47 | 32 | 5 | 6 |
| Detection confidence 0.3 | 38 | 29 | 4 | 7 |
| Contrast stretch | 14 | 11 | 1 | 6 |
| Histogram equalization | 3 | 3 | 0 | 7 |

The skin tint turns the frame gray and maps dark to light onto a range of skin tones. It was chosen with the existing 0.5 border because it gave the fewest wrong letters among the strongest options and reuses the existing padded frame.

Exploratory runs, which no committed script or report reproduces:

- The tint colors were the best of three hand-picked pairs.
- A fourth attempt with a larger border was not adopted. It recovered more photos, but false hands on 408 painted-out photos rose from 11 to 21.
- MediaPipe's video mode, which follows the last known hand region, was not adopted. On 1,120 simulated video frames it gave 955 right and 34 wrong letters, against 956 and 19 for single images, and it was not faster.

## Result

Settings and the threshold were chosen on training and validation images. Accuracy on the test split was measured once, after they were fixed. Test images were also used for two checks that did not influence any setting: comparing JavaScript with Python, and choosing clips for the fake camera.

The classifier was retrained because 150 more hands are now found in the dataset. The threshold stayed at 0.55, chosen on validation.

| Test split, 1,004 images | Before | After |
| --- | --- | --- |
| Precision of accepted letters | 98.0% | 98.0% |
| Recall when a hand is detected | 95.3% | 95.0% |
| Recall over all images | 78.2% | 80.0% |
| Images with a detected hand | 824 | 845 |

Recall when a hand is detected fell slightly because the recovered hands are harder. On the 855 color photos alone, recall is now 93.9%; none of the 149 drawings is detected. The browser and Python made the same decision on all 1,004 images (`test-split.json`). On validation they agreed on 1,003 of 1,004 (`validation-split.json`).

The latencies inside those two files were measured while other programs kept the laptop busy. Use the table below instead.

## Cost in live video

Still images run every attempt. Live video allows one retry per frame: it keeps the retry that last found a hand and switches when that one finds nothing. With each validation photo shown for four frames, 24 photos had no hand on the first frame and 6 from the second frame on, with 15 wrong letters throughout (`validation-live.json`).

| Page with a fake camera | Median per frame | Frames per second |
| --- | --- | --- |
| No hand, before (`live-page-no-hand-before.json`) | 37.8 ms | 14.9 |
| No hand, after (`live-page-no-hand.json`) | 41.6 ms | 15 |
| Hand found at once, before (`live-page-hand-before.json`) | 31.2 ms | 15 |
| Hand found at once, after (`live-page-hand.json`) | 31.3 ms | 15 |
| Hand found only by the tinted retry (`live-page-tinted.json`) | 70.4 ms | 11.4 |

The last row is the slowest of the clips tried. The previous version did not show the expected letter on that clip within 15 seconds, so it has no report file.

## Limitations

- Many images in the dataset are rotated or cropped copies of the same photos. Near-duplicate grouping does not catch all of them, so related images can be in different splits, and these results are likely better than results on new people would be.
- The gain on webcams is unknown. It should appear mainly when lighting or a colored background makes skin look unusual.

## Commands

```bash
python ml/asl_model.py extract && python ml/asl_model.py train
python -m ml.study_detection --report reports/hand-detection/study.json
python -m ml.export_browser_model --fixture --full-fixture full.json
ASL_PARITY_FIXTURE=full.json ASL_PARITY_REPORT=reports/hand-detection/classifier-parity.json \
  node --test frontend/tests/classifier-parity.test.cjs
python -m ml.evaluate_browser --report reports/hand-detection/validation-split.json
python -m ml.evaluate_browser --live 4 --report reports/hand-detection/validation-live.json
python -m ml.evaluate_browser --split test --report reports/hand-detection/test-split.json
python -m ml.evaluate_browser --camera-clip L L.y4m    # contains a dataset image; do not commit
python -m ml.evaluate_browser --camera-clip W W.y4m --camera-pass tinted
node scripts/browser_check.mjs --video W.y4m --expect W --report reports/hand-detection/live-page-tinted.json
```
