# Word building and the page

Measured on 2027-01-02 with an Apple M4 (16 GB) and headless Chrome 159. The page now reads all spelling with the [sequence model](../sequence-model/README.md) instead of the 24-letter classifier. These are results on recorded phone videos and made-up clips. **Nobody has measured live webcams.**

Everything here uses validation clips. The test set was scored once in the sequence model report and was not used again. The rules below were also chosen on these clips, so expect somewhat worse results on new people.

`scripts/evaluate_words.mjs` runs the page's own `word-builder.js` and `word-suggestions.js`, not a copy. Results are in `validation.json`.

## The page's default: A to Z and space

On the 815 validation clips with only letters and spaces (names and places, 15 signers):

| Setting | Character error | Spaces found | Spaces that are right |
| --- | --- | --- | --- |
| A to Z and space, as the model gives them | 11.9% | 69% | 84% |
| The same, with the page's space rules | **11.9%** | 69% | 85% |
| All characters allowed instead | 12.3% | 69% | 84% |

- This is worse than the test result of 9.4%, and cannot be compared with it: other signers, and only names and places. On all 4,061 validation clips, with all characters allowed, the error is 10.0%.
- The 82% of spaces in the test report includes addresses. In names and places alone it is 69% here.
- Errors of single signers range from 2.3% to 18.6%.
- The page's second setting, "With numbers and symbols", allows everything the model knows. Digits alone were not offered, because that set was never measured.

## Spaces from pauses

The page adds a space when no hand was visible for one second, unless there is one already.

| Clips | Without the rule | With the rule |
| --- | --- | --- |
| 815 real phrases, spaces found | 68.5% | 68.5% |
| 200 pairs of phrases, hand away for 1.5 s between them | 78.3% | 78.9% |
| 150 made-up words with held letters | 90.7% | 90.7% |

**The rule hardly helps.** The model already reads most pauses as spaces, and the missing spaces are where signers do not pause at all. It stays because it costs nothing (11.86% error with it, 11.85% without) and makes "lower your hand for a space" dependable. A pause with the hand still in view does not count: adding spaces after 1.5 seconds without a new letter would raise the error on held letters from 4% to 32%.

## Letters that nobody signed

No guard was worth its price, so the page has none.

| Guard | Error, real phrases | Error, held letters | Resting hands with a character (of 150) | Characters before signing |
| --- | --- | --- | --- | --- |
| **None (used)** | 11.9% | 4.1% | 31 | 48 |
| Confidence at least 0.5 | 13.0% | 4.2% | 28 | 48 |
| Confidence at least 0.6 | 16.6% | 5.8% | 26 | 41 |
| Hand visible for 0.14 s | 12.4% | 4.1% | 31 | 46 |
| Hand visible for 0.3 s | 14.5% | 17.8% | 24 | 9 |

Instead, mistakes are easy to see and undo. Letters read with a confidence below 0.6 are marked: 23.6% of them were wrong, against 4.8% of the others. Undo takes back one step at a time, including chosen words, typing, and Clear.

## Word suggestions

Three words at most, from the 30,000 most frequent English words ([source and license](../../frontend/words/README.md)). The ranking adds up how common a word is and how likely the model is to misread it as the typed letters. The page never changes text by itself.

The confusions always come from the other 14 signers, never from the signer being scored. The few other settings were chosen on these same clips.

| | Names and places (real) | Common words (made up) |
| --- | --- | --- |
| Words | 1,667 | 600 |
| Read right at once | 743 (45%) | 510 (85%) |
| Lost to a missed or extra space | 586 | 1 |
| Misread otherwise | 338 | 89 |
| Right word is the first suggestion | 171 | 66 |
| Right word is one of three | 225 (67% of misread) | 80 (90% of misread) |
| **Right, if the person always picks it** | **58%** | **98%** |
| Right word is offered when half of it is spelled | 303 of 666 | 307 of 447 |

- **Common words are a friendly test.** They are spelled with held letters from still photos and were drawn from the word list itself, so the right word is always in the list.
- 77 of the 338 misread names and places are not in the list. Nothing can be suggested for them.
- **The word list does most of the work.** Other ways to rank the same words, scored by how often the right word is one of three:

| Ranking | Misread, names and places (338) | Misread, common words (89) | Half-spelled, names and places (666) | Half-spelled, common words (447) |
| --- | --- | --- | --- | --- |
| **Confusions and word frequency (used)** | 225 | 80 | 303 | 307 |
| The same costs for every letter, with frequency | 214 | 82 | 284 | 309 |
| Confusions without frequency | 224 | 79 | 224 | 125 |

- Knowing the model's confusions adds a little for names and places and nothing for common words. Word frequency hardly matters for misread words, but it does for completing half-spelled ones. The costs for every letter were only roughly tuned (wrong 4, missed 3, extra 5).
- When a space was missed between two words, the page offers the pair. This worked for all 39 such pairs whose words are both in the list, out of 75.
- A suggestion takes about 2 ms.

## Samples

Three validation clips, as hand points only ([source and license](../../frontend/samples/README.md)). They run through the same code and model as the camera. They were picked by hand, so they say nothing about accuracy. One has a real mistake (TOXAS for TEXAS) to show a suggestion fixing it.

## Speed and size

| | This page | Before (hand detection report) |
| --- | --- | --- |
| Downloaded on the first visit, uncompressed | 24.3 MB | 21.2 MB |
| Samples ready, local server | 0.13 to 0.18 s | none |
| Camera ready, local server | 0.21 to 0.28 s | 0.20 s |
| Samples ready at 20 Mbps | 2.3 s | none |
| Camera ready at 20 Mbps | 10.5 s | 9.0 s (first browser version) |
| Frame rate, still hand (limit is 15) | 15.0 | 15.0 |
| Frame rate, three validation videos | 14.6 | 14.6 with the model beside the old page |
| Hand finder per frame, hand in view | 29.8 ms | 31.3 ms with the classifier |
| Sequence model per frame | 4.4 ms | |

The letter model loads first, so samples work long before the 19 MB hand finder has arrived. The word list loads last and does not hold up either.

The three videos spell "elizabeth nj", "jeramiah velasquez", and "jaime zavala". The page read `ELIZABTH NJ ERAMAHEASQUEZ JAIME ZAVALA`.

## Checks in Chrome

`scripts/browser_check.mjs` runs in GitHub Actions on every pull request and on `main` (`live-page.json`). It plays all three samples and compares the text, picks a suggestion and undoes it, and starts a fake camera. No request was made while the camera was on, and none went to another site.

- The page fits at 1440, 1024, 768, 390, and 320 pixels without sideways scrolling, and controls are at least 44 pixels high (`layoutsThatFit`).
- Every one of the 19 keyboard stops shows a focus outline.
- axe-core 4.10.3 found no WCAG 2.2 A or AA violations at 1440 and 390 pixels. It could not judge the contrast of two texts, the camera status and the placeholder. A separate test computes the contrast of all the page's text colors, including these two, and requires at least 4.5:1.
- No person with a screen reader or other assistive technology has tried the page.

## Commands

```bash
python -m ml.build_word_list
export ASL_DATA=ml/data                      # the processed data, see ../sequence-model
python -m ml.export_samples
python -m ml.page_events events.json         # needs ml/requirements-train.txt
node scripts/evaluate_words.mjs events.json  # also writes frontend/words/confusions.json
node scripts/browser_check.mjs --report reports/word-building/live-page.json
node scripts/browser_check.mjs --video L.y4m --expect L --seconds 10 --report reports/word-building/live-page-hand.json
node scripts/browser_check.mjs --video L.y4m --expect L --seconds 3 --mbps 20 --report reports/word-building/live-page-20mbps.json
node scripts/browser_check.mjs --video spell.y4m --spell --seconds 20 --report reports/word-building/live-page-spelling.json
```

The two videos come from `ml.evaluate_browser --camera-clip L L.y4m` and `ml.fingerspelling_checks camera-clip`. They show a dataset photo and people; do not commit them.
