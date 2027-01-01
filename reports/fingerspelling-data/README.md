# Fingerspelling data

Built on 2027-01-01. 43,155 clips of ASL fingerspelling, stored as hand landmarks with a text label, for training and testing the sequence model. The dataset itself is not in this repository; the commands below rebuild it.

## Result

| Set | Clips | Signers | Characters | Letters A-Z | J | Z | Hours | Frames | Hand found while signing |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Train | 33,524 | 117 | 709,891 | 564,301 | 5,722 | 4,319 | 71.1 | 3,874,629 | 91.7% |
| Validation | 4,500 | 15 | 83,392 | 64,427 | 350 | 296 | 8.6 | 469,426 | 88.6% |
| Test | 4,419 | 15 | 82,059 | 63,604 | 345 | 277 | 9.2 | 500,634 | 89.6% |
| SigNN J and Z | 712 | unknown | 712 | 712 | 316 | 396 | 0.5 | 30,006 | 92.2% (all frames) |

- The splits are FSboard's own. No signer is in two of them; the build stops if one is.
- `summary.json` has the count of every character and the clips, signing hand, and detection rate of every signer. Signer ids are FSboard's anonymous codes.
- The processed files take 2.5 GB.
- SigNN does not say who signs, so it has no split and cannot show how a model does on new people.

## Why FSboard's own landmarks are not used

Each hand should have 63 values: x, y, and z for 21 points. The published files hold only 23 of them. The values were written as one list (x0, y0, z0, x1, ...), and the x, y, and z columns each copied 21 values in a row from it, starting one place apart. The x column therefore reads x0, y0, z0, x1, and so on.

- All 311,185 stored hands in three files, one per split, have this fault (`stored-landmarks.json`).
- Points 0 to 6 can be put back in order. Points 8 to 20, which are most of the fingers, are not in the file, so no reordering can restore them. Point 7 has lost its depth.

To prove this, the same hands were read again from the videos. Errors are shares of the palm length, from the wrist to the middle knuckle.

| Comparison | 15 clips, 15 signers | 693 clips, 118 signers |
| --- | --- | --- |
| Points 0 to 6, put back in order | 0.05 | 0.05 |
| Same, against the hand one second later | 0.30 | 0.29 |
| All points, read as published | 2.03 | 2.06 |

These are medians. The stored landmarks begin at the start of the annotation, not of the video file. Shifting them by single frames confirms that: the error is lowest within one frame of that start.

## What was extracted instead

MediaPipe Hand Landmarker, the model file the page uses, read a subset of the videos under the page's conditions: at most 640 pixels, 15 frames per second, and one retry per frame.

- **Choice of clips.** At most 300 clips per signer from each split of the URLs, addresses, and names, and for training also 100 per signer from the everyday phrases, which have no validation or test part. Phrases without any letter (phone numbers) are left out.
- **Rare letters.** In training, every other clip has a J, Q, X, or Z while the signer has such clips, so these letters are more common than in real text. Validation and test are plain random samples.
- **The signing hand** is the side seen in most frames. It matches the side in FSboard's files in 686 of 693 clips.

### How this differs from FSboard's MediaPipe Holistic landmarks

| | FSboard files | This dataset and the page |
| --- | --- | --- |
| Hand points | 7 usable of 21 | 21 |
| Image coordinates | yes | yes |
| World coordinates | no | yes |
| Left or right | from the body pose | from the hand itself; they agree on 98.7% of hands |
| Frames per second | about 30 | at most 15 |
| Frames with a hand, same clips | 81.7% | 89.5% |
| Face and body | yes | no |

### Does the browser produce the same input?

The page's recognizer and Python read the same 817 frames from 8 validation signers (`browser-comparison.json`).

- Both found the same number of hands in all frames and called every hand the same side.
- World landmarks differ by 0.00002 palm lengths at the median and 0.0003 at the 99th percentile.
- The current letter classifier made the same decision on 816 frames.

The dataset was extracted on Linux machines. For those 817 frames, the dataset differs from the same code on a Mac by about as little as the browser does.

The classifier can therefore be scored on this dataset, because every frame has the world landmarks it needs. Validation and test are the shared benchmark for both models; `clips.json` lists the clip ids. No model has been scored on the test set.

## Gaps and limitations

- **Missed hands are kept as gaps.** A frame without the signing hand is stored as NaN. The longest gap in a clip is typically one frame, but one clip in ten has a gap of about a third of a second or more.
- 46 FSboard clips have no hand at all, and 139 have fewer frames with a hand than CTC needs for their text. They stay in the dataset and are counted in `summary.json`.
- **Few left-handed test signers.** Only 5 test clips and 343 validation clips are signed with the left hand, against 6,074 in training.
- Some signers have clips with each hand. Some of these may be detection errors.
- 11 SigNN files have a damaged part. The readable frames were kept. In 181 of the 712 videos the kept frames are 50 or 100 ms apart instead of an even 67.
- No validation or test phrase also appears in training.
- These are phone videos of people who were asked to spell. Results on them are not webcam results.

## Files

Each folder in `ml/data/fingerspelling/processed/` has `clips.json`, with one entry per clip, and arrays with one row per frame. `load_set` in `ml/fingerspelling_data.py` opens them. A clip's frames are `array[start:start + frames]`.

| Array | Content |
| --- | --- |
| `image.npy` | 21 points: x and y as shares of the image width and height, and depth |
| `world.npy` | 21 points in meters |
| `time_ms.npy`, `frame.npy` | time and frame number in the video |
| `hands.npy` | how many hands were found |
| `pass.npy` | 0 none, 1 plain, 2 padded, 3 tinted |

`signing_ms` in `clips.json` marks when the phrase was signed. The margins before and after it often have no hand.

## Commands

The extra packages need their own environment, because the app does not use them.

```bash
python3.12 -m venv ml/data/fingerspelling/venv
ml/data/fingerspelling/venv/bin/pip install -r ml/requirements-data.txt
ml/data/fingerspelling/venv/bin/python -m ml.fingerspelling_data plan       # sizes only
ml/data/fingerspelling/venv/bin/python -m ml.fingerspelling_data build      # extract, then assemble
ml/data/fingerspelling/venv/bin/python -m ml.fingerspelling_checks stored
ml/data/fingerspelling/venv/bin/python -m ml.fingerspelling_checks browser
```

`extract` saves every 25 clips and continues where it stopped. Each worker has about three videos on disk at a time and deletes them after reading. The full run downloads about 380 GB, so it ran as 15 GitHub Actions jobs of 69 to 120 minutes (`.github/workflows/fingerspelling-data.yml`, started by hand). To use that, unpack each job's artifact into `ml/data/fingerspelling/parts/` and run `assemble`.

## Sources

- FSboard by Georg et al., [Kaggle](https://www.kaggle.com/datasets/googleai/fsboard), [paper](https://arxiv.org/abs/2407.15806), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes: a subset of the videos was converted to hand landmarks. Its authors ask users not to identify the signers and to blur faces in any example shown. This project publishes no frames at all.
- SigNN ASL alphabet videos, J and Z, [Kaggle](https://www.kaggle.com/datasets/signnteam/asl-sign-language-alphabet-videos-j-z), CC0.
