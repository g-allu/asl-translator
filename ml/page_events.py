"""Write what the page would receive from the sequence model for the validation clips.

ASL_DATA=... python -m ml.page_events OUTPUT.json
node scripts/evaluate_words.mjs OUTPUT.json

The second command runs the page's own word building and suggestions on these events, so
its rules are chosen and measured without a second copy of them. Validation only: the
test set was scored once and is not used again. The output holds no landmarks.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import asl_model as asl
    from . import evaluate_sequence as evaluate
    from . import sequence_data as data
    from . import train_sequence as training
    from .sequence_model import BLANK, CHARACTERS
else:
    import asl_model as asl
    import evaluate_sequence as evaluate
    import sequence_data as data
    import train_sequence as training
    from sequence_model import BLANK, CHARACTERS

WORDS = asl.ROOT.parent / "frontend/words/english.txt"
MODES = {"letters": evaluate.LETTERS + " ", "all": CHARACTERS}


def character_runs(log_probabilities: np.ndarray, times: np.ndarray, allowed: str) -> list[list]:
    """[time, character, confidence at that frame, highest confidence, frames] for every character the page shows."""
    scores = log_probabilities.copy()
    scores[:, [index + 1 for index, character in enumerate(CHARACTERS) if character not in allowed]] = -np.inf
    best = scores.argmax(axis=1)
    starts = np.flatnonzero(np.diff(best, prepend=BLANK) != 0)
    runs = []
    for start, stop in zip(starts, [*starts[1:], len(best)]):
        if best[start] != BLANK:
            sure = np.exp(scores[start:stop, best[start]])
            runs.append([round(float(times[start]), 1), CHARACTERS[best[start] - 1], round(float(sure[0]), 4), round(float(sure.max()), 4), int(stop - start)])
    return runs


def hand_spans(seen: np.ndarray, times: np.ndarray) -> list[list[float]]:
    """[first, last] time of each run of frames with a hand."""
    edges = np.flatnonzero(np.diff(np.concatenate([[False], seen, [False]]).astype(int)))
    return [[round(float(times[start]), 1), round(float(times[stop - 1]), 1)] for start, stop in edges.reshape(-1, 2)]


def common_words(count: int) -> list[str]:
    """Everyday words, drawn evenly from the 3,000 most frequent ones with 3 to 9 letters."""
    words = [word for word in WORDS.read_text().split() if 3 <= len(word) <= 9][:3000]
    return [words[index] for index in np.random.default_rng(17).choice(len(words), count, replace=False)]


def clips_with_pauses(frames: data.Frames, rows: list[dict], count: int, hand_away_ms: float) -> list[data.Sample]:
    """Two clips of one signer in a row, joined by a time without a hand."""
    generator, by_signer = np.random.default_rng(19), {}
    for row in rows:
        by_signer.setdefault(row["signer"], []).append(row)
    chosen = []
    for _ in range(count):
        group = by_signer[sorted(by_signer)[generator.integers(len(by_signer))]]
        pair = [data.whole_clip(frames, group[index], tail=0) for index in generator.choice(len(group), 2, replace=False)]
        steps = int(hand_away_ms / data.FRAME_MS)
        empty = np.full(steps, -1)
        away = data.Sample(empty, empty, np.zeros(steps, np.float32), data.FRAME_MS * np.arange(steps), "")
        chosen.append(data.join([pair[0], away, pair[1], away]))
    return chosen


def main() -> None:
    import torch

    from .export_sequence_model import BROWSER_MODEL, load_exported

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    arguments = parser.parse_args()
    torch.set_num_threads(2)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    network = load_exported(BROWSER_MODEL)[0].to(device)

    stills = dict(np.load(data.PREPARED / "stills.npz"))
    frames = data.Frames({name: data.load_prepared(data.PREPARED / name) for name in ("validation", "signn")}, stills, "validation")
    # As in the sequence model report: phrases that are also in the test set are left out.
    test_phrases = {row["phrase"] for row in json.loads((data.PREPARED / "test/clips.json").read_text())}
    rows = [row for row in frames.clips["validation"] if row["phrase"] not in test_phrases]

    def read(table, samples, extra) -> list[dict]:
        outputs = training.predict(network, training.Inputs(table, device), samples)
        return [
            {
                "text": sample.text, **more, "end": round(float(sample.time_ms[-1]), 1),
                "hand": hand_spans(sample.first >= 0, sample.time_ms),
                "runs": {mode: character_runs(output, sample.time_ms, allowed) for mode, allowed in MODES.items()},
            }
            for sample, output, more in zip(samples, outputs, extra)
        ]

    result = {"model_sha256": asl.sha256(BROWSER_MODEL)}
    result["clips"] = read(
        frames, [data.whole_clip(frames, row) for row in rows],
        [{"signer": row["signer"], "signing_ms": row["signing_ms"]} for row in rows])

    def made_up(samples):
        table, plain = evaluate.render(frames, samples, evaluate.NOISE)
        return read(table, plain, [{}] * len(plain))

    generator = np.random.default_rng(18)
    motion = evaluate.motion_rows(frames)
    result["common_words"] = made_up([data.spell(frames, word, generator, (300, 1000), motion) for word in common_words(600)])
    result["held_letters"] = made_up(training.held_samples(frames, 150, 31, {}))
    result["held_letters_with_spaces"] = made_up(training.held_samples(frames, 150, 32, {}, spaces=True))
    words = [row for row in rows if set(row["phrase"]) <= set(MODES["letters"]) and row["signing_ms"]]
    joined = clips_with_pauses(frames, words, 200, 1500)
    result["clips_with_pauses"] = read(frames, joined, [{}] * len(joined))
    result["resting_hands"] = made_up(evaluate.resting(frames, rows, 150))
    arguments.output.write_text(json.dumps(result))
    print({name: len(value) for name, value in result.items() if isinstance(value, list)}, f"saved to {arguments.output}")


if __name__ == "__main__":
    main()
