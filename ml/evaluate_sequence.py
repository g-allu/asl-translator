"""Compare the exported sequence model with the letter classifier and the page's voting rule.

python -m ml.evaluate_sequence validation          # settings are chosen here
python -m ml.evaluate_sequence test                # run once, after everything is fixed

Both read the same frames: what the page would get, one hand at a time.
"""

from __future__ import annotations

import argparse
from collections import deque
import hashlib
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import asl_model as asl
    from . import fingerspelling_data as spelling
    from . import sequence_data as data
    from . import sequence_scores as scoring
    from . import train_sequence as training
    from .sequence_model import FRAME_MS
else:
    import asl_model as asl
    import fingerspelling_data as spelling
    import sequence_data as data
    import sequence_scores as scoring
    import train_sequence as training
    from sequence_model import FRAME_MS

REPORTS = asl.ROOT.parent / "reports/sequence-model"
LETTERS_24 = "".join(letter.lower() for letter in asl.LETTERS)
LETTERS = "abcdefghijklmnopqrstuvwxyz"
# The page's rule before the sequence model: the constants in ml/browser/voting-rule.js.
PAGE_RULE = {"window": 800, "hold": 600, "share": 0.6, "min_frames": 3, "threshold": None}


# --- The letter classifier ---

def classifier_outputs(shapes: np.ndarray, seen: np.ndarray, cache: Path | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Best letter index and its probability per frame; -1 where no hand is seen."""
    bundle = asl.load_model()
    key = f"{asl.sha256(asl.MODEL)} {hashlib.sha256(np.ascontiguousarray(shapes)).hexdigest()}"
    if cache and cache.exists():
        saved = np.load(cache)
        if str(saved["model"]) == key and len(saved["best"]) == len(seen):
            return saved["best"], saved["confidence"]
    best, confidence = np.full(len(seen), -1, dtype=np.int8), np.zeros(len(seen), dtype=np.float32)
    rows = np.flatnonzero(seen)
    for start in range(0, len(rows), 20_000):
        part = rows[start:start + 20_000]
        probabilities = bundle["model"].predict_proba(asl.model_features(shapes[part].reshape(-1, 63)))
        best[part], confidence[part] = probabilities.argmax(axis=1), probabilities.max(axis=1)
        if cache:
            print(f"classifier: {start + len(part):,} of {len(rows):,} frames", flush=True)
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, best=best, confidence=confidence, model=key)
    return best, confidence


def voted_events(best, confidence, time_ms, rule: dict, threshold: float) -> list[tuple[int, str]]:
    """Port of updateVotes in ml/browser/voting-rule.js. A character is written whenever a new letter is shown.

    The page needs a click per letter. Writing each shown letter is the same as a user who never misses one.
    """
    recent, shown, last_seen, events = deque(), None, 0.0, []
    minimum = rule["threshold"] if rule["threshold"] is not None else threshold
    for frame, now in enumerate(time_ms):
        letter = int(best[frame]) if best[frame] >= 0 and confidence[frame] >= minimum else None
        recent.append((now, letter, float(confidence[frame])))
        while recent[0][0] <= now - rule["window"]:
            recent.popleft()
        weights, counts = {}, {}
        for _, vote, weight in recent:
            if vote is not None:
                weights[vote] = weights.get(vote, 0.0) + weight
                counts[vote] = counts.get(vote, 0) + 1
        leader = max(weights, key=weights.get) if weights else None
        locked = (
            leader is not None and now - recent[0][0] >= rule["window"] / 2
            and weights[leader] / max(sum(weights.values()), 1e-9) >= rule["share"]
            and counts[leader] >= max(rule["min_frames"], len(recent) / 2)
        )
        if locked and leader != shown:
            shown, last_seen = leader, now
            events.append((frame, LETTERS_24[leader]))
        elif shown is not None and letter == shown:
            last_seen = now
        if shown is not None and now - last_seen > rule["hold"]:
            shown = None
    return events


# --- Samples ---

def render(frames: data.Frames, samples: list[data.Sample], noise: float, seed: int = 0) -> tuple[data.Frames, list[data.Sample]]:
    """Work out blended hands once, so that both models read identical landmarks."""
    generator = np.random.default_rng([seed, 5])
    shapes, positions, times, plain, offset = [], [], [], [], 0
    for sample in samples:
        blend = sample.blend[:, None]
        shape = frames.shape[sample.first] * (1 - blend[..., None]) + frames.shape[sample.second] * blend[..., None]
        shape = shape.astype(np.float64) + generator.normal(0, noise, shape.shape) if noise else shape.astype(np.float64)
        shape = data.normalize_hands(shape)
        place = frames.position[sample.first] * (1 - blend) + frames.position[sample.second] * blend
        if sample.shift is not None:
            place[:, :2] += sample.shift * np.exp(place[:, 2:])
        shape[sample.first < 0] = np.nan
        place[sample.first < 0] = np.nan
        shapes.append(shape.astype(np.float32))
        positions.append(place.astype(np.float32))
        times.append(sample.time_ms)
        index = np.where(sample.first < 0, -1, np.arange(len(sample)) + offset)
        plain.append(data.Sample(index, index, np.zeros(len(sample), np.float32), sample.time_ms, sample.text, None, sample.marks))
        offset += len(sample)
    table = object.__new__(data.Frames)
    table.shape, table.position, table.time_ms = np.concatenate(shapes), np.concatenate(positions), np.concatenate(times)
    table.seen = np.isfinite(table.shape[:, 0, 0])
    return table, plain


def classifier_on(samples: list[data.Sample], best: np.ndarray, confidence: np.ndarray, rule: dict, threshold: float) -> list[list]:
    """Events per sample. best and confidence have one entry per table row."""
    return [
        voted_events(
            np.where(sample.first >= 0, best[sample.first], -1), confidence[sample.first],
            sample.time_ms, rule, threshold,
        )
        for sample in samples
    ]


def text_of(events: list) -> str:
    return "".join(character for _, character in events)


def keep(text: str, allowed: str) -> str:
    return "".join(character for character in text if character in allowed)


def collapse(text: str) -> str:
    return "".join(character for at, character in enumerate(text) if at == 0 or text[at - 1] != character)


# --- Comparisons ---

def comparisons(truths: list[str], guesses: list[str]) -> dict:
    """The same output under four readings of what counts."""
    words = [index for index, text in enumerate(truths) if set(text) <= set(LETTERS + " ")]
    only = lambda allowed, rows, change=lambda text: text: scoring.scores(
        [change(keep(truths[row], allowed)) for row in rows], [change(keep(guesses[row], allowed)) for row in rows])
    everything = range(len(truths))
    return {
        "all_characters": scoring.scores(truths, guesses),
        "letters_a_to_z_only": only(LETTERS, everything),
        "24_shared_letters_only": only(LETTERS_24, everything),
        "24_shared_letters_in_phrases_of_letters": only(LETTERS_24, words),
        "24_shared_letters_in_phrases_of_letters_then_repeats_merged": only(LETTERS_24, words, collapse),
    }


def by_signer(rows: list[dict], truths: list[str], guesses: list[str]) -> dict:
    groups: dict = {}
    for row, truth, guess in zip(rows, truths, guesses):
        groups.setdefault(row["signer"], ([], []))[0].append(truth)
        groups[row["signer"]][1].append(guess)
    return {signer: round(scoring.error_rate(*pair), 4) for signer, pair in sorted(groups.items())}


def signer_interval(rows: list[dict], truths: list[str], ours: list[str], theirs: list[str] | None = None, draws: int = 2000) -> list[float]:
    """95% interval of the error rate (or of the difference) when signers, not clips, are drawn again."""
    def edits(guesses):
        table = {}
        for row, truth, guess in zip(rows, truths, guesses):
            result = scoring.scores([truth], [guess])
            entry = table.setdefault(row["signer"], [0, 0])
            entry[0] += result["wrong"] + result["missed"] + result["extra"]
            entry[1] += result["characters"]
        return np.array([table[signer] for signer in sorted(table)], dtype=float)

    first, second = edits(ours), edits(theirs) if theirs is not None else None
    picks = np.random.default_rng(0).integers(len(first), size=(draws, len(first)))
    rate = lambda table: table[picks, 0].sum(1) / table[picks, 1].sum(1)
    values = rate(first) - (rate(second) if second is not None else 0)
    return [round(float(value), 4) for value in np.percentile(values, [2.5, 97.5])]


# --- Measurements beyond whole clips ---

SETTINGS = REPORTS / "settings.json"
NOISE = 0.015  # palm lengths, per coordinate and frame, on hands that come from still photos
RESULTS = data.DATA / "sequence/classifier"


class Readers:
    """The exported model and the classifier under both voting rules, reading the same samples."""

    def __init__(self, network, settings: dict, device: str):
        self.network, self.device = network.to(device), device
        self.threshold = asl.load_model()["metadata"]["threshold"]
        self.rules = {"classifier_page_rule": PAGE_RULE, "classifier_tuned_rule": settings["classifier_rule"]}

    def __call__(self, frames: data.Frames, samples: list[data.Sample], cache: Path | None = None, skip_classifier: bool = False) -> dict[str, list[list]]:
        outputs = training.predict(self.network, training.Inputs(frames, self.device), samples)
        found = {"sequence_model": [scoring.greedy_events(output) for output in outputs]}
        found["sequence_model_letters_only"] = [scoring.greedy_events(output, LETTERS) for output in outputs]
        if not skip_classifier:
            best, confidence = classifier_outputs(frames.shape, frames.seen, cache)
            for name, rule in self.rules.items():
                found[name] = classifier_on(samples, best, confidence, rule, self.threshold)
        return found


def delays(samples: list[data.Sample], events: list[list]) -> dict:
    """Milliseconds from the moment a held letter is reached until it appears, for letters that were read correctly.

    Repeated letters are left out, because it is unclear which of the two was read.
    """
    waits = []
    for sample, found in zip(samples, events):
        at = reached = 0
        text = keep(sample.text, LETTERS)
        for true, guessed in scoring.align(text, text_of(found)):
            if true and true == guessed and true not in (text[max(0, reached - 1):reached] + text[reached + 1:reached + 2]):
                waits.append(sample.time_ms[found[at][0]] - sample.marks[reached][1])
            reached += bool(true)
            at += bool(guessed)
    return {"letters": len(waits), **percentiles(waits)}


def percentiles(values) -> dict:
    if not len(values):
        return {"median_ms": None, "p90_ms": None}
    return {"median_ms": round(float(np.median(values))), "p90_ms": round(float(np.percentile(values, 90)))}


def cut_off(rows: list[dict], samples: list[data.Sample], events: list[list], waits=(0, 200, 400, 600, 1000)) -> dict:
    """Error rate if the text is read this long after the signer stopped."""
    truths = [sample.text for sample in samples]
    result = {}
    for wait in waits:
        guesses = [
            text_of([event for event in found if sample.time_ms[event[0]] <= row["signing_ms"][1] + wait])
            for row, sample, found in zip(rows, samples, events)
        ]
        result[f"{wait}_ms_after_signing"] = round(scoring.error_rate(truths, guesses), 4)
    last = [
        sample.time_ms[found[-1][0]] - row["signing_ms"][1]
        for row, sample, found in zip(rows, samples, events) if found and found[-1][1] == sample.text[-1]
    ]
    return {**result, "last_character_after_signing_ended": percentiles(last)}


def unwanted(rows: list[dict], samples: list[data.Sample], events: list[list]) -> dict:
    """Characters shown before the signer started (annotated start minus a margin)."""
    minutes = count = 0.0
    for row, sample, found in zip(rows, samples, events):
        limit = row["signing_ms"][0] - data.REST_MARGIN_MS
        minutes += max(0.0, limit - sample.time_ms[0]) / 60_000
        count += sum(sample.time_ms[frame] < limit for frame, _ in found)
    return {"minutes_before_signing": round(minutes, 2), "characters": int(count), "per_minute": round(count / max(minutes, 1e-9), 2)}


def resting(frames: data.Frames, rows: list[dict], count: int, seconds: float = 5.0) -> list[data.Sample]:
    """Hold one waiting hand from before signing still, as if a user rests it in front of the camera."""
    generator, samples = np.random.default_rng(11), []
    for index in generator.permutation(len(rows)):
        waiting = data.rest_rows(frames, rows[index])
        if len(waiting) < 2:
            continue
        length = int(seconds * 15)
        still = np.concatenate([np.full(5, -1), waiting, np.full(length, waiting[-1])])
        samples.append(data.Sample(still, still, np.zeros(len(still), np.float32), FRAME_MS * np.arange(len(still)), ""))
        if len(samples) == count:
            break
    return samples


def long_streams(rows: list[dict], samples: list[data.Sample], clips: int = 20) -> list[data.Sample]:
    """Clips of one signer in a row without a restart."""
    groups: dict = {}
    for row, sample in zip(rows, samples):
        groups.setdefault(row["signer"], []).append(sample)
    return [data.join(group[:clips]) for _, group in sorted(groups.items()) if len(group) >= clips]


def motion_rows(frames: data.Frames) -> dict[str, list[dict]]:
    return {
        letter: [row for row in frames.clips["signn"] if row["phrase"] == letter and data.signn_held_out(row) and row["frames_with_hand"] > 8]
        for letter in "jz"
    }


def measure(split: str, readers: Readers) -> dict:
    names = [split, "signn"]
    stills = dict(np.load(data.PREPARED / "stills.npz"))
    frames = data.Frames({name: data.load_prepared(data.PREPARED / name) for name in names}, stills, split)
    others = {"validation": "test", "test": "validation"}[split]
    other_phrases = {row["phrase"] for row in json.loads((data.PREPARED / others / "clips.json").read_text())}
    everything = frames.clips[split]
    alone = np.array([row["phrase"] not in other_phrases for row in everything])
    report: dict = {
        "split": split,
        "clips": len(everything), "signers": len({row["signer"] for row in everything}),
        "phrases_also_in_" + others: len({row["phrase"] for row in everything} & other_phrases),
        "clips_with_those_phrases": int((~alone).sum()),
    }
    # Validation scores leave out the phrases it shares with the test set.
    rows = [row for row, keeps in zip(everything, alone) if keeps or split == "test"]
    samples = [data.whole_clip(frames, row) for row in rows]
    truths = [row["phrase"] for row in rows]

    # The cache covers the whole split; stills and SigNN are classified separately below.
    only = object.__new__(data.Frames)
    size = everything[-1]["start"] + everything[-1]["frames"]
    only.shape, only.position, only.time_ms, only.seen = (getattr(frames, name)[:size] for name in ("shape", "position", "time_ms", "seen"))
    found = readers(only, samples, RESULTS / f"{split}.npz")
    texts = {name: [text_of(events) for events in all_events] for name, all_events in found.items()}
    report["fluent_clips"] = {name: comparisons(truths, guesses) for name, guesses in texts.items()}
    if split == "test":
        unshared = [index for index, row in enumerate(rows) if row["phrase"] not in other_phrases]
        report["fluent_clips_without_shared_phrases"] = {
            name: comparisons([truths[i] for i in unshared], [guesses[i] for i in unshared]) for name, guesses in texts.items()
        }
    in_24 = lambda items: [keep(text, LETTERS_24) for text in items]
    report["signer_intervals_95"] = {
        "sequence_model_all_characters": signer_interval(rows, truths, texts["sequence_model"]),
        "difference_to_page_rule_24_letters": signer_interval(rows, in_24(truths), in_24(texts["sequence_model"]), in_24(texts["classifier_page_rule"])),
        "difference_to_tuned_rule_24_letters": signer_interval(rows, in_24(truths), in_24(texts["sequence_model"]), in_24(texts["classifier_tuned_rule"])),
    }
    report["by_signer"] = {name: by_signer(rows, in_24(truths), in_24(texts[name])) for name in ("sequence_model", "classifier_tuned_rule")}
    away = [index for index, row in enumerate(rows) if not (frames.seen & ~np.isfinite(frames.position[:, 0]))[row["start"]:row["start"] + row["frames"]].any()]
    report["clips_without_frames_of_only_the_other_hand"] = {
        "note": "The dataset has no image position for frames that show only the other hand, so their movement is 0 here but not on the page.",
        "clips": len(away), "sequence_model_all_characters": scoring.error_rate([truths[i] for i in away], [texts["sequence_model"][i] for i in away]),
    }
    left = [index for index, row in enumerate(rows) if row["signing_hand"] == "left"]
    report["left_handed_clips"] = comparisons([truths[i] for i in left], [texts["sequence_model"][i] for i in left])["all_characters"] if left else None
    report["per_character"] = {name: scoring.per_character(truths, texts[name]) for name in ("sequence_model", "classifier_page_rule", "classifier_tuned_rule")}
    report["text_shown_after_signing"] = cut_off(rows, samples, found["sequence_model"])
    report["characters_before_signing"] = {name: unwanted(rows, samples, events) for name, events in found.items()}
    empty = [index for index, row in enumerate(rows) if row["frames_with_hand"] == 0]
    report["clips_without_any_hand"] = {"clips": len(empty), **{name: sum(len(guesses[i]) for i in empty) for name, guesses in texts.items()}}

    def compare(chosen: list[data.Sample], noise: float = 0.0, seed: int = 0) -> tuple[list[data.Sample], dict]:
        table, plain = render(frames, chosen, noise, seed)
        return plain, readers(table, plain)

    def error(chosen, found, allowed=None):
        change = (lambda text: keep(text, allowed)) if allowed else (lambda text: text)
        return {
            name: {key: value for key, value in scoring.scores(
                [change(sample.text) for sample in chosen], [change(text_of(events)) for events in all_events]).items()}
            for name, all_events in found.items()
        }

    # Slower and less regular video than the recordings.
    generator = np.random.default_rng(21)
    some = [samples[index] for index in generator.permutation(len(samples))[:200]]
    report["changed_speed_24_letters"] = {"clips": len(some)}
    for name, slowdown, interval, jitter in (
        ("as_recorded", None, FRAME_MS, 0.0), ("10_frames_per_second_uneven", 1, 90, 0.11), ("7.5_frames_per_second_uneven", 1, 120, 0.11), ("2_times_slower", 2, FRAME_MS, 0.0), ("3_times_slower", 3, FRAME_MS, 0.0),
    ):
        changed = some if slowdown is None else [data.change_speed(sample, slowdown, generator, interval, jitter) for sample in some]
        plain, events = compare(changed)
        report["changed_speed_24_letters"][name] = {key: round(value["character_error_rate"], 4) for key, value in error(plain, events, LETTERS_24).items()}

    streams = long_streams(rows, samples)
    plain, events = compare(streams)
    first_clips: dict = {}
    for row, truth, guess in zip(rows, truths, texts["sequence_model"]):
        first_clips.setdefault(row["signer"], []).append((truth, guess))
    chosen = [pair for pairs in first_clips.values() if len(pairs) >= 20 for pair in pairs[:20]]
    spaceless = lambda items: [item.replace(" ", "") for item in items]
    report["long_streams_without_spaces"] = {
        "streams": len(streams), "clips_each": 20, "minutes": round(sum(sample.time_ms[-1] for sample in streams) / 60_000, 1),
        "one_stream": round(scoring.error_rate(spaceless([s.text for s in plain]), spaceless([text_of(e) for e in events["sequence_model"]])), 4),
        "same_clips_alone": round(scoring.error_rate(spaceless([a for a, _ in chosen]), spaceless([b for _, b in chosen])), 4),
    }

    # Slow spelling of random letters, each held still: the use the page was built for.
    report["held_letters"] = {"note": "Random letters from still photos of the same split, blended into motion, with added shake."}
    for name, hold in (("held_0.5_to_2_seconds", (500, 2000)), ("held_2_to_5_seconds", (2000, 5000))):
        chosen = training.held_samples(frames, 150 if hold[1] <= 2000 else 60, 31, {}, hold)
        plain, events = compare(chosen, NOISE)
        report["held_letters"][name] = {
            "errors": error(plain, events), "repeats_merged": {
                key: round(scoring.error_rate([collapse(s.text) for s in plain], [collapse(text_of(e)) for e in all_events]), 4)
                for key, all_events in events.items()
            },
            "delay": {key: delays(plain, all_events) for key, all_events in events.items()},
        }
        if hold[1] <= 2000:
            report["held_letters"]["per_letter"] = {
                key: scoring.per_character([s.text for s in plain], [text_of(e) for e in events[key]])
                for key in ("sequence_model", "classifier_page_rule")
            }
    if split == "validation":  # SigNN has no test part, so this is checked once, with the other validation results.
        motion = motion_rows(frames)
        chosen = [data.whole_clip(frames, row) for letter in "jz" for row in motion[letter]]
        plain, events = compare(chosen)
        report["signn_j_and_z_not_trained_on"] = {
            "note": "Signers are unknown, so these people may also be in the training clips.",
            **{letter: {
                "clips": len(motion[letter]),
                **{f"{key}_exactly_right": sum(text_of(e) == letter for s, e in zip(plain, events[key]) if s.text == letter)
                   for key in ("sequence_model", "sequence_model_letters_only")},
            } for letter in "jz"},
            "read_as": {letter: dict(sorted(scoring.Counter(text_of(e) for s, e in zip(plain, events["sequence_model"]) if s.text == letter).items(), key=lambda item: -item[1])) for letter in "jz"},
        }

    rest = resting(frames, rows, 150)
    plain, events = compare(rest, NOISE)
    minutes = sum(sample.time_ms[-1] for sample in plain) / 60_000
    report["resting_hand_held_still"] = {
        "note": "Made-up stress test: a third of a second without a hand, the hand's real movement before signing, then its last pose frozen for 5 seconds with added shake.",
        "hands": len(rest), "minutes": round(minutes, 1),
        **{name: {"characters": sum(len(e) for e in all_events), "hands_with_a_character": sum(bool(e) for e in all_events)} for name, all_events in events.items()},
    }
    nothing = np.full(15 * 120, -1)
    silent = data.Sample(nothing, nothing, np.zeros(len(nothing), np.float32), FRAME_MS * np.arange(len(nothing)), "")
    report["two_minutes_without_a_hand"] = {name: len(e[0]) for name, e in compare([silent])[1].items()}
    return report


def tune(readers: Readers) -> dict:
    """Pick the classifier's best voting rule for fluent spelling, on validation."""
    stills = dict(np.load(data.PREPARED / "stills.npz"))
    frames = data.Frames({"validation": data.load_prepared(data.PREPARED / "validation")}, stills, "validation")
    test_clips = json.loads((data.PREPARED / "test/clips.json").read_text())
    rows = training.choose_validation(frames, test_clips)
    rows = [rows[index] for index in np.random.default_rng(3).permutation(len(rows))[:600]]
    samples = [data.whole_clip(frames, row) for row in rows]
    size = frames.clips["validation"][-1]["start"] + frames.clips["validation"][-1]["frames"]
    best, confidence = classifier_outputs(frames.shape[:size], frames.seen[:size], RESULTS / "validation.npz")
    truths = [keep(row["phrase"], LETTERS_24) for row in rows]
    trials = []
    for window in (135, 200, 270, 400, 600, 800):
        for hold in (70, 200, 600):
            for share in (0.5, 0.6, 0.8):
                for min_frames in (2, 3):
                    for threshold in (0.3, 0.55, 0.75, 0.9):
                        rule = {"window": window, "hold": hold, "share": share, "min_frames": min_frames, "threshold": threshold}
                        guesses = [text_of(events) for events in classifier_on(samples, best, confidence, rule, 0.0)]
                        trials.append({"rule": rule, "error": scoring.error_rate(truths, guesses)})
    trials.sort(key=lambda trial: trial["error"])
    page = [text_of(events) for events in classifier_on(samples, best, confidence, PAGE_RULE, readers.threshold)]
    return {
        "clips": len(rows), "classifier_rule": trials[0]["rule"], "classifier_rule_error_24_letters": trials[0]["error"],
        "page_rule_error_24_letters": scoring.error_rate(truths, page), "classifier_rules_tried": len(trials),
        "next_best_rules": trials[1:4],
    }


def write_browser_clips(readers: Readers, count: int, path: Path) -> None:
    """Raw validation landmarks and the text scored here, to run through the JavaScript model. Do not commit the file."""
    clips, arrays = spelling.load_set(data.PROCESSED / "validation")
    chosen = [clips[index] for index in np.random.default_rng(8).permutation(len(clips))[:count]]
    frames = data.Frames(
        {"validation": data.load_prepared(data.PREPARED / "validation")}, dict(np.load(data.PREPARED / "stills.npz")), "validation")
    samples = [data.whole_clip(frames, row) for row in chosen]
    outputs = training.predict(readers.network, training.Inputs(frames, readers.device), samples)
    written = []
    for row, sample, output in zip(chosen, samples, outputs):
        rows = slice(row["start"], row["start"] + row["frames"])
        world, other = data.page_shapes(arrays, rows.start, rows.stop)
        if other.any():
            continue  # Their image position was not stored.
        visible = np.isfinite(world[:, 0, 0]).tolist() + [False] * data.TAIL_FRAMES
        image = arrays["image"][rows]
        written.append({
            "aspect": row["width"] / row["height"], "text": scoring.greedy_text(output),
            "frames": [
                {"time": float(now), "world": world[at].tolist() if seen else None, "image": image[at, :, :2].tolist() if seen else None}
                for at, (now, seen) in enumerate(zip(sample.time_ms, visible))
            ],
        })
    path.write_text(json.dumps(written))
    print(f"Saved {len(written)} clips to {path}")


def main() -> None:
    import torch

    if __package__:
        from .export_sequence_model import BROWSER_MODEL, load_exported
    else:
        from export_sequence_model import BROWSER_MODEL, load_exported
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["tune", "validation", "test", "browser-clips"])
    parser.add_argument("--model", type=Path, default=BROWSER_MODEL)
    parser.add_argument("--output", type=Path, help="not for test, which has one report")
    parser.add_argument("--clips", type=int, default=200, help="how many clips browser-clips writes")
    arguments = parser.parse_args()
    torch.set_num_threads(2)
    settings = json.loads(SETTINGS.read_text()) if SETTINGS.exists() and arguments.split != "tune" else {"classifier_rule": PAGE_RULE}
    readers = Readers(load_exported(arguments.model)[0], settings, "mps" if torch.backends.mps.is_available() else "cpu")
    if arguments.split == "browser-clips":
        write_browser_clips(readers, arguments.clips, arguments.output)
        return
    output = arguments.output or (SETTINGS if arguments.split == "tune" else REPORTS / f"{arguments.split}.json")
    if arguments.split == "test":
        output = REPORTS / "test.json"
        if output.exists():
            raise SystemExit(f"{output} exists. The test set is scored once.")
        if settings.get("model_sha256") != asl.sha256(arguments.model):
            raise SystemExit("The settings were chosen for another model. Run tune first.")
    result = {"model_sha256": asl.sha256(arguments.model), **(tune(readers) if arguments.split == "tune" else measure(arguments.split, readers))}
    rounded = json.loads(json.dumps(result), parse_float=lambda value: round(float(value), 4))
    asl.write_json(output, rounded)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
