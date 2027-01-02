"""Decoding and scoring shared by training and evaluation."""

from __future__ import annotations

from collections import Counter

import numpy as np

if __package__:
    from .sequence_model import BLANK, CHARACTERS
else:
    from sequence_model import BLANK, CHARACTERS


def greedy_events(log_probabilities: np.ndarray, allowed: str = CHARACTERS) -> list[tuple[int, str]]:
    """(frame, character) for each character, at the frame where a live page would show it.

    allowed limits the output, for example to letters. The other characters are never chosen.
    """
    scores = log_probabilities
    if allowed != CHARACTERS:
        blocked = [index + 1 for index, character in enumerate(CHARACTERS) if character not in allowed]
        scores = scores.copy()
        scores[:, blocked] = -np.inf
    best = scores.argmax(axis=1)
    previous = np.concatenate([[BLANK], best[:-1]])
    return [(int(frame), CHARACTERS[best[frame] - 1]) for frame in np.flatnonzero((best != BLANK) & (best != previous))]


def greedy_text(log_probabilities: np.ndarray, allowed: str = CHARACTERS) -> str:
    return "".join(character for _, character in greedy_events(log_probabilities, allowed))


def align(truth: str, guess: str) -> list[tuple[str, str]]:
    """Cheapest edit path as (true, guessed) pairs. An empty string marks a missed or extra character."""
    cost = np.zeros((len(truth) + 1, len(guess) + 1), dtype=int).tolist()
    for i in range(len(truth) + 1):
        cost[i][0] = i
    cost[0] = list(range(len(guess) + 1))
    for i, a in enumerate(truth, 1):
        above, row = cost[i - 1], cost[i]
        for j, b in enumerate(guess, 1):
            row[j] = min(above[j - 1] + (a != b), above[j] + 1, row[j - 1] + 1)
    pairs, i, j = [], len(truth), len(guess)
    while i or j:
        if i and j and cost[i][j] == cost[i - 1][j - 1] + (truth[i - 1] != guess[j - 1]):
            i, j = i - 1, j - 1
            pairs.append((truth[i], guess[j]))
        elif i and cost[i][j] == cost[i - 1][j] + 1:
            i -= 1
            pairs.append((truth[i], ""))
        else:
            j -= 1
            pairs.append(("", guess[j]))
    return pairs[::-1]


def error_rate(truths: list[str], guesses: list[str]) -> float:
    """Character error rate: all edits divided by all true characters. Extra characters can push it above 1."""
    return scores(truths, guesses)["character_error_rate"]


def scores(truths: list[str], guesses: list[str]) -> dict:
    counts = Counter()
    for truth, guess in zip(truths, guesses, strict=True):
        for true, guessed in align(truth, guess):
            counts["correct" if true == guessed else "missed" if not guessed else "extra" if not true else "wrong"] += 1
    total = counts["correct"] + counts["missed"] + counts["wrong"]
    return {
        "clips": len(truths), "characters": total,
        "character_error_rate": (counts["missed"] + counts["wrong"] + counts["extra"]) / max(total, 1),
        **{name: counts[name] for name in ("correct", "wrong", "missed", "extra")},
    }


def per_character(truths: list[str], guesses: list[str]) -> dict[str, dict]:
    """Recall, precision, and the most common mistakes of each character."""
    seen, said, right, mistakes = Counter(), Counter(), Counter(), {}
    for truth, guess in zip(truths, guesses, strict=True):
        for true, guessed in align(truth, guess):
            seen[true] += 1
            said[guessed] += 1
            right[true] += true == guessed
            if true != guessed and true:
                mistakes.setdefault(true, Counter())[guessed or "missed"] += 1
    return {
        character: {
            "count": seen[character], "recall": right[character] / seen[character] if seen[character] else None,
            "precision": right[character] / said[character] if said[character] else None,
            "mistakes": dict(mistakes.get(character, Counter()).most_common(3)),
        }
        for character in sorted((set(seen) | set(said)) - {""})
    }
