# Sequence model

Measured on 2027-01-02 with an Apple M4 (16 GB). A small model that reads fingerspelling as it is signed, including J, Z, digits, and spaces, in the browser. These are results on recorded phone videos and still photos. Nobody has measured live webcam accuracy yet. The page uses this model since the [word building](../word-building/README.md) change; "the page's rule" below means the earlier page.

## Result

Test set: 4,419 clips of fluent spelling (URLs, addresses, and names) from 15 signers who are not in the training data, scored once (`test.json`). Character error rate counts wrong, missed, and extra characters, so lower is better and it can exceed 100%.

| Character error rate on test | Sequence model | Letter classifier, page's rule | Letter classifier, tuned rule |
| --- | --- | --- | --- |
| All characters | **9.4%** | 91.8% | 55.5% |
| A to Z only | **8.5%** | 89.9% | 53.7% |
| Only the 24 letters both models know | **8.5%** | 89.8% | 53.8% |
| Same, only phrases made of letters and spaces | **9.0%** | 89.8% | 43.5% |
| Same, then repeated letters merged | **8.0%** | 89.8% | 42.0% |

Drawing signers again at random gives a 95% interval of 6.4% to 13.0% for the first number. Single signers range from 1.75% to 30.1% on the 24 letters.

**How to read this fairly**

- The first row is not a fair contest. The classifier cannot write J, Z, digits, spaces, or punctuation.
- The page's voting rule was made for holding one letter at a time, so it loses almost everything in fluent spelling. The *tuned rule* is the best of 432 voting rules for fluent validation clips. It is the fairer opponent.
- The last two rows remove digits, which the classifier would read as letters, and double letters, which it cannot write while the hand stays still. This is the kindest reading for the classifier. "Merged" also joins equal letters across a word gap, for both models.
- The classifier's letters are written down automatically here. On the page, a person clicks to add each one.
- 332 phrases occur in both validation and test, from different signers. They were left out of every choice made on validation (439 clips). Without them (452 clips), the test error is 8.9%.

Published reference: FSboard's ByT5 baseline reports 11.1%. **This is not like for like.** It was scored on the full test set with face and body landmarks. This test set is a subset with at most 300 clips per signer and no phrases made only of digits.

## Slow, held letters

People on the page will often hold each letter. No such recordings with known text exist here, so this check is made up: random letters from still test photos, blended into motion, with added shake. It is the classifier's home ground, because both it and part of the sequence model's practice come from the same photo collection. Some of those photos may be edited copies of each other across the training and test parts, so both columns may be too good.

| Test photos, error rate | Sequence model | Page's rule | Tuned rule |
| --- | --- | --- | --- |
| Held 0.5 to 2 seconds (900 letters) | 5.2% | 8.9% | 9.6% |
| Same, repeated letters merged | 5.1% | 4.5% | 5.1% |
| Held 2 to 5 seconds (360 letters) | 4.7% | 7.2% | 17.2% |
| Same, repeated letters merged | 4.9% | 4.3% | 14.9% |

**Count this as comparable, not as a win.** The sequence model is ahead on the plain count, and slightly behind once repeated letters are merged. It also makes a different kind of mistake: 42 wrong and 5 missed letters, against 16 wrong and 64 missed for the page's rule, which stays silent when unsure.

## Live behavior

The model only looks back, so reading frame by frame gives the same numbers as whole clips, apart from the frames with only the other hand described below.

| Question | Test result |
| --- | --- |
| How long after a held letter is reached does it appear? | median 0.22 s, 90% within 0.27 s (page's rule: 0.40 s and 0.45 s) |
| Error when the text is read at the moment signing ends | 9.8%, and 9.4% from 0.2 s later |
| 10 uneven frames per second instead of 15 (200 clips, 24 letters) | 10.65% instead of 9.98% |
| 7.5 uneven frames per second | 13.3% |
| Clips slowed down 2 and 3 times | 11.1% and 11.9% |
| 42 minutes in 15 streams without a restart (without spaces) | 7.6%, against 7.5% for the same clips alone |

The delay leaves out letters next to an equal letter, and covers only letters that were read correctly.

**Letters that nobody signed**

| Situation | Sequence model | Page's rule |
| --- | --- | --- |
| Two minutes without a hand | 0 | 0 |
| 3 clips where no hand was found | 0 | 0 |
| Before the signer starts (18.5 minutes of raising or waiting hands) | 69 characters | 58 |
| A hand's real movement before signing, then its last pose frozen for 5 seconds (150 hands, made up) | 41 hands gave a character | 82 |

A resting hand in view can still produce a letter. The page therefore needs Undo and should not treat every letter as certain.

## Letters

Share of each letter that was read correctly in the test set.

| Letter | Count | Sequence model | Its precision | Classifier, tuned rule | Most common mistakes of the sequence model |
| --- | --- | --- | --- | --- | --- |
| A | 6,242 | 96% | 96% | 74% | missed 112, Y 42, T 20 |
| B | 1,122 | 96% | 95% | 82% | missed 17, C 10, U 3 |
| C | 2,865 | 96% | 94% | 85% | missed 66, U 4, O 4 |
| D | 2,185 | 97% | 95% | 70% | missed 33, O 8, K 7 |
| E | 6,086 | 93% | 97% | 38% | missed 185, O 143, M 21 |
| F | 810 | 91% | 92% | 90% | 9 50, missed 12, space 3 |
| G | 1,306 | 95% | 94% | 73% | missed 32, L 8, P 8 |
| H | 1,949 | 97% | 98% | 87% | missed 42, N 4, U 4 |
| I | 4,079 | 95% | 96% | 73% | missed 69, Y 54, J 17 |
| J | 345 | 97% | 88% | cannot | I 5, missed 5, Y 1 |
| K | 1,084 | 96% | 93% | 85% | missed 15, P 6, U 4 |
| L | 3,509 | 94% | 87% | 70% | missed 128, I 12, D 10 |
| M | 2,208 | 97% | 94% | 26% | missed 30, O 11, N 6 |
| N | 4,245 | 96% | 96% | 73% | missed 86, M 18, space 9 |
| O | 4,960 | 95% | 92% | 40% | missed 123, 0 34, M 16 |
| P | 1,409 | 94% | 93% | 71% | missed 36, K 19, Q 7 |
| Q | 85 | 89% | 75% | 39% | missed 3, G 3, A 1 |
| R | 4,726 | 93% | 96% | 43% | missed 133, U 128, C 6 |
| S | 3,713 | 94% | 97% | 55% | missed 106, A 61, E 15 |
| T | 4,090 | 93% | 95% | 54% | missed 119, N 36, D 11 |
| U | 1,788 | 91% | 87% | 49% | R 64, missed 59, V 5 |
| V | 914 | 92% | 92% | 81% | 2 39, missed 13, W 6 |
| W | 2,357 | 96% | 92% | 52% | missed 38, 6 30, 2 3 |
| X | 249 | 94% | 97% | 84% | 1 3, T 3, missed 2 |
| Y | 1,001 | 91% | 84% | 26% | I 50, missed 23, space 8 |
| Z | 277 | 92% | 85% | cannot | L 6, missed 5, - 2 |

- Spaces are found 82% of the time. Signers often do not pause between words.
- Digits that look like letters cause many mistakes: 6 and W, 9 and F, 2 and V, 0 and O. If only letters are allowed, the error on phrases made of letters goes from 9.0% to 8.9%, and digits are then read as letters.
- SigNN has J and Z signed alone. Of the 144 clips that were kept out of training, 66 of 68 J and all 76 Z were read exactly right. This was also looked at during development, and the same people may be in the training clips, so it is a check and not a test.

## What is unproven

- **Webcams.** Everything here is phone video, still photos, or changed versions of them.
- **Left-handed signers.** Training mirrors 30% of samples. The 312 left-handed validation clips have 8.7% errors, but the 5 such test clips have 70.8%. Five clips are too few to conclude anything, but it is a reason to test with a left-handed person.
- **Wording.** All test phrases are URLs, addresses, and names, like most of the training phrases. There is no language model, and the made-up practice uses mostly random letters, but the network itself can still have learned common endings such as ".com".
- **Movement between words** was only checked as it occurs in the recordings.
- **Frames with only the other hand.** The dataset has no image position for them, so their movement is zero here but not on the page. They occur in 113 of the 4,419 test clips. Without those clips the error is 9.1%.

## The model

| | |
| --- | --- |
| Input per frame | 20 hand points, 64 distances, angles, and directions (the classifier's own), palm movement, hand seen or not, time since the last frame |
| Hands | the page's rule: exactly one hand, otherwise the frame counts as empty |
| Layers | 4 causal convolutions over 7 frames, 2 GRU layers, 384 wide, 4,223,663 parameters |
| Output | blank, A to Z, 0 to 9, space, and `./-:_+=?%`, trained with CTC and read greedily, without a language model |
| File | 4.32 MB with 8-bit weights. All results use these rounded weights |
| Training | 18 epochs, 60 minutes of GPU time (`training-log.json`), seed 7, in several sittings. Random noise made on the GPU is not repeated exactly after a pause |

Training samples are real clips (slowed down up to 4 times or sped up, with lower and uneven frame rates, gaps, and joined clips), 20% made-up held spelling from training photos and SigNN, and 3% idle hands without text. Hands are mirrored, turned, stretched, and shaken. 135 clips that are too short for CTC were left out of training only.

A first short run, whose results are not kept as a report (4 epochs, 1.9 million parameters, 12% made-up spelling) reached 14.4% on validation and lost to the classifier on held letters (11.9% against 8.2%). The final run has more held practice and lower frame rates for that reason. It was the only full run, so better settings may exist. Validation results of the final model are in `validation.json` (10.0% on all characters).

## In the browser

- `frontend/sequence-model.js` runs the model without any library. On 194 validation clips (23,233 frames) it gave exactly the text that Python scored, at 3.3 ms per frame in Node.js (`browser-parity.json`).
- In headless Chrome, with three validation videos as the camera, the real page kept 14.6 frames per second with the model running after each frame, at a median of 4.5 ms (`live-page.json`). It read "elizabeth nj", "jeramiah velasquez", and "jaime zavala" as `elizabth njeramaheasqez jaime -avala `.

## Recommendation for the page

1. Use the sequence model for spelling. It wins clearly on fluent spelling, is comparable on held letters, adds J, Z, and double letters, and needs no click per letter.
2. Allow only A to Z and space by default (`createSequenceReader(model, { allowed: "abcdefghijklmnopqrstuvwxyz " })`), and offer digits and symbols as a separate mode. Only the full character set and A to Z without space were measured, so check this setting.
3. Add spaces from pauses too, because the model misses about one in six.
4. Keep the letter classifier only if a one-letter practice mode is wanted. Running both for the same text adds cost without a measured benefit.
5. Check with real webcams, slow spelling, a resting hand, and a left-handed person before making any claim about live accuracy.

## Commands

```bash
python3.12 -m venv ml/data/sequence/venv
source ml/data/sequence/venv/bin/activate
pip install -r ml/requirements-train.txt pytest
# Needs the processed data from reports/fingerspelling-data. ASL_DATA can point to another ml/data folder.
python -m ml.sequence_data
python -m ml.train_sequence --name main --set epochs=18 width=384 conv_layers=4 recurrent_layers=2 made_up_share=0.2
python -m ml.export_sequence_model ml/data/sequence/runs/main/model.pt --fixture
python -m ml.evaluate_sequence tune          # choose the classifier's voting rule on validation
python -m ml.evaluate_sequence validation
python -m ml.evaluate_sequence test          # refuses to run twice
python -m ml.evaluate_sequence browser-clips --output clips.json
ASL_SEQUENCE_CLIPS=clips.json node --test frontend/tests/sequence-parity.test.cjs
ml/data/fingerspelling/venv/bin/python -m ml.fingerspelling_checks camera-clip --names CLIP ... --output spell.y4m    # shows a person; do not commit
node scripts/browser_check.mjs --video spell.y4m --spell --seconds 20
```

`ASL_DUTY=0.5` lets the GPU rest half of the time. Stopping the training with Ctrl+C saves it, and the same command continues.

Data: FSboard by Georg et al. ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)) and SigNN (CC0); see [the data report](../fingerspelling-data/README.md).
