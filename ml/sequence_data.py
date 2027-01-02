"""Inputs for the sequence model: real clips, and made-up spelling from still letters.

"prepare" turns the processed landmarks into one compact table of frames per set. A
training sample is then only a list of row numbers into that table, so blending,
slowing down, and joining clips costs little.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path

import numpy as np

if __package__:
    from . import asl_model as asl
    from . import fingerspelling_data as spelling
    from .sequence_model import FRAME_MS, INDEX, hand_positions, normalize_hands
else:
    import asl_model as asl
    import fingerspelling_data as spelling
    from sequence_model import FRAME_MS, INDEX, hand_positions, normalize_hands

# Git worktrees do not have the data, so ASL_DATA can point to another checkout's ml/data.
DATA = Path(os.environ.get("ASL_DATA", asl.ROOT / "data"))
PROCESSED = DATA / "fingerspelling/processed"
PREPARED = DATA / "sequence/prepared"
STILLS = DATA / "processed"
# Frames without a hand after a clip, so that a late letter still has time to appear.
TAIL_FRAMES = 15
REST_MARGIN_MS = 300
SIGNN_HELD_OUT = 5  # one SigNN clip in five is never trained on


def page_shapes(arrays: dict[str, np.ndarray], start: int, stop: int) -> tuple[np.ndarray, np.ndarray]:
    """spelling.page_world for a range of rows, and which rows hold the other hand (their position is unknown)."""
    world = np.array(arrays["world"][start:stop])
    world[arrays["hands"][start:stop] != 1] = np.nan
    first, last = np.searchsorted(arrays["other_frame"], (start, stop))
    rows = arrays["other_frame"][first:last] - start
    world[rows] = arrays["other_world"][first:last]
    other = np.zeros(stop - start, dtype=bool)
    other[rows] = True
    return world, other


def prepare_set(source: Path, target: Path) -> None:
    rows, arrays = spelling.load_set(source)
    total = len(arrays["world"])
    aspect = np.ones(total, dtype=np.float32)
    for row in rows:
        aspect[row["start"]:row["start"] + row["frames"]] = row["width"] / row["height"]
    target.mkdir(parents=True, exist_ok=True)
    shape = np.lib.format.open_memmap(target / "shape.npy", mode="w+", dtype=np.float16, shape=(total, 21, 3))
    position = np.lib.format.open_memmap(target / "position.npy", mode="w+", dtype=np.float32, shape=(total, 3))
    for start in range(0, total, 200_000):
        stop = min(total, start + 200_000)
        world, other = page_shapes(arrays, start, stop)
        shape[start:stop] = normalized = normalize_hands(world.astype(np.float64))
        place = hand_positions(normalized, np.asarray(arrays["image"][start:stop], dtype=np.float64), aspect[start:stop])
        place[other] = np.nan
        position[start:stop] = place
    np.save(target / "time_ms.npy", np.asarray(arrays["time_ms"], dtype=np.float32))
    (target / "clips.json").write_text(json.dumps(rows))


def right_hand_stills(train: dict) -> dict[str, np.ndarray]:
    """Still letters as right hands. FSboard's known signing hands teach a small model to tell the sides apart."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    generator = np.random.default_rng(asl.SEED)
    picked = {}
    for side in spelling.SIDES:
        rows = [row for row in train["clips"] if row["source"] != "signn" and row["signing_hand"] == side.lower()]
        frames = np.concatenate([np.arange(row["start"], row["start"] + row["frames"]) for row in rows])
        frames = frames[np.isfinite(train["shape"][frames, 0, 0])]
        picked[side] = np.sort(generator.choice(frames, 20_000, replace=False))
    shapes = np.concatenate([train["shape"][picked[side]] for side in spelling.SIDES]).reshape(-1, 63)
    is_left = np.repeat([True, False], 20_000)
    order = generator.permutation(len(shapes))
    cut = len(order) * 4 // 5
    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
    model.fit(asl.model_features(shapes[order[:cut]]), is_left[order[:cut]])
    print("hand side accuracy on unused frames:", round(model.score(asl.model_features(shapes[order[cut:]]), is_left[order[cut:]]), 4))
    data = dict(np.load(STILLS / "features.npz", allow_pickle=False))
    if str(data["feature_version"]) != asl.FEATURE_VERSION:
        raise ValueError("Incompatible feature cache; extract features again")
    usable = np.isfinite(data["features"]).all(axis=1)
    features = data["features"].copy()
    left = np.zeros(len(features), dtype=bool)
    left[usable] = model.predict(asl.model_features(features[usable]))
    features[left] = asl.mirror_landmarks(features[left])
    splits = json.loads((STILLS / "splits.json").read_text())["splits"]
    return {
        "shape": features.reshape(-1, 21, 3).astype(np.float16), "labels": data["labels"], "usable": usable,
        **{name: usable & np.isin(data["rows"], rows) for name, rows in splits.items()},
    }


def load_prepared(folder: Path) -> dict:
    return {
        "clips": json.loads((folder / "clips.json").read_text()),
        **{name: np.load(folder / f"{name}.npy") for name in ("shape", "position", "time_ms")},
    }


def signn_held_out(row: dict) -> bool:
    return int(hashlib.sha256(row["clip"].encode()).hexdigest(), 16) % SIGNN_HELD_OUT == 0


def targets(text: str) -> list[int]:
    return [INDEX[character] for character in text if character in INDEX]


@dataclass
class Sample:
    """Row i is a blend of table rows first[i] and second[i]. Row -1 means that no hand is visible."""

    first: np.ndarray
    second: np.ndarray
    blend: np.ndarray
    time_ms: np.ndarray
    text: str
    shift: np.ndarray | None = None  # extra movement in palm lengths
    marks: list = field(default_factory=list)  # (letter, time reached, time left) for made-up spelling

    def __len__(self):
        return len(self.first)


class Frames:
    """All rows that samples can use, with the clips and stills they belong to."""

    def __init__(self, sets: dict[str, dict], stills: dict[str, np.ndarray], still_split: str):
        shapes, positions, times, self.clips = [], [], [], {}
        offset = 0
        for name, data in sets.items():
            shapes.append(data["shape"])
            positions.append(data["position"])
            times.append(data["time_ms"])
            self.clips[name] = [{**row, "start": row["start"] + offset} for row in data["clips"]]
            offset += len(data["shape"])
        chosen = np.flatnonzero(stills[still_split])
        shapes.append(stills["shape"][chosen])
        positions.append(np.zeros((len(chosen), 3), dtype=np.float32))
        times.append(np.zeros(len(chosen), dtype=np.float32))
        self.stills = {
            str(letter).lower(): offset + np.flatnonzero(stills["labels"][chosen] == letter)
            for letter in np.unique(stills["labels"])
        }
        self.shape = np.concatenate(shapes)
        self.position = np.concatenate(positions)
        self.time_ms = np.concatenate(times)
        self.seen = np.isfinite(self.shape[:, 0, 0])


def whole_clip(frames: Frames, row: dict, tail: int = TAIL_FRAMES) -> Sample:
    """The clip as recorded, followed by frames without a hand."""
    index = np.arange(row["start"], row["start"] + row["frames"])
    index = np.where(frames.seen[index], index, -1)
    time = frames.time_ms[row["start"]:row["start"] + row["frames"]].astype(np.float64)
    last = time[-1] if len(time) else 0.0
    index = np.concatenate([index, np.full(tail, -1)])
    time = np.concatenate([time, last + FRAME_MS * np.arange(1, tail + 1)])
    return Sample(index, index, np.zeros(len(index), dtype=np.float32), time, row["phrase"])


def frame_times(duration: float, generator: np.random.Generator, interval: float, jitter: float) -> np.ndarray:
    """Times at which a camera page would read frames. The page never reads two within 66 ms."""
    steps = interval * (1 + jitter * generator.exponential(1.0, int(duration / interval) + 2))
    times = np.cumsum(steps) - steps[0]
    return times[times <= duration]


def resample(sample: Sample, source_ms: np.ndarray, time_ms: np.ndarray, seen: np.ndarray) -> Sample:
    """Read a recorded sample at other moments. Only works on samples that are not blended yet."""
    after = np.searchsorted(sample.time_ms, source_ms, side="right").clip(1, max(1, len(sample) - 1))
    before = after - 1
    after = np.minimum(after, len(sample) - 1)
    span = np.maximum(sample.time_ms[after] - sample.time_ms[before], 1e-6)
    blend = np.clip((source_ms - sample.time_ms[before]) / span, 0, 1)
    first, second = sample.first[before], sample.first[after]
    # A blend needs a hand on both sides. Otherwise take the nearer frame.
    nearest = np.where(blend < 0.5, first, second)
    both = (first >= 0) & (second >= 0)
    return Sample(
        np.where(both, first, nearest), np.where(both, second, nearest),
        np.where(both, blend, 0).astype(np.float32), time_ms, sample.text,
    )


def change_speed(sample: Sample, slowdown: float, generator: np.random.Generator, interval: float, jitter: float, seen=None) -> Sample:
    duration = (sample.time_ms[-1] - sample.time_ms[0]) * slowdown
    times = frame_times(duration, generator, interval, jitter)
    return resample(sample, sample.time_ms[0] + times / slowdown, times, seen)


def join(samples: list[Sample], pause_ms: float = FRAME_MS, separator: str = " ") -> Sample:
    times, offset, shifts = [], 0.0, []
    for sample in samples:
        times.append(sample.time_ms - sample.time_ms[0] + offset)
        offset = times[-1][-1] + pause_ms
        shifts.append(sample.shift if sample.shift is not None else np.zeros((len(sample), 2), dtype=np.float32))
    marks = [
        (letter, start + time[0] - sample.time_ms[0], end + time[0] - sample.time_ms[0])
        for sample, time in zip(samples, times) for letter, start, end in sample.marks
    ]
    return Sample(
        *(np.concatenate([getattr(sample, name) for sample in samples]) for name in ("first", "second", "blend")),
        np.concatenate(times), separator.join(sample.text for sample in samples if sample.text), np.concatenate(shifts), marks,
    )


def rest_rows(frames: Frames, row: dict) -> np.ndarray:
    """Frames with a hand from before the signer started: lowered, rising, or waiting hands."""
    if not row["signing_ms"]:
        return np.empty(0, dtype=int)
    index = np.arange(row["start"], row["start"] + row["frames"])
    return index[frames.seen[index] & (frames.time_ms[index] < row["signing_ms"][0] - REST_MARGIN_MS)]


def spell(
    frames: Frames, text: str, generator: np.random.Generator, hold_ms: tuple[float, float], motion_clips: dict[str, list[dict]],
    rest: list[dict] = (), rest_share: float = 0.0, interval: float = FRAME_MS, jitter: float = 0.0, tail: int = TAIL_FRAMES,
) -> Sample:
    """Spell text slowly: hold a still photo's hand for each letter and blend between letters.

    J and Z come from whole SigNN clips. A double letter moves sideways, as signers do.
    """
    # Key poses: (row, blend target) segments on a timeline.
    segments, marks, now, drift = [], [], 0.0, 0.0
    previous = -1

    def add(first, second, duration, shift_to):
        nonlocal now, drift
        segments.append((now, duration, first, second, drift, shift_to))
        now += duration
        drift = shift_to

    for position, letter in enumerate(text):
        if letter == " ":
            kind = generator.random()
            pause = generator.uniform(350, 1200)
            rows = rest_rows(frames, rest[generator.integers(len(rest))]) if len(rest) and kind < rest_share else []
            if len(rows):
                still = int(generator.choice(rows))
                add(previous, still, 200, drift)
                add(still, still, pause, drift)
                previous = still
            elif kind < 0.6:
                add(-1, -1, pause, drift)
                previous = -1
            else:
                add(previous, previous, pause, drift + generator.normal(0, 0.5))
            continue
        if letter in motion_clips:
            row = motion_clips[letter][generator.integers(len(motion_clips[letter]))]
            index = np.arange(row["start"], row["start"] + row["frames"])
            index = index[frames.seen[index]]
            times = frames.time_ms[index] - frames.time_ms[index[0]]
            add(previous, int(index[0]), generator.uniform(100, 350), drift)
            begin = now
            segments.append((now, float(times[-1]), index, times, drift, drift))
            now += float(times[-1]) + FRAME_MS
            marks.append((letter, begin, now))
            previous = int(index[-1])
            continue
        if letter not in frames.stills:
            raise ValueError(f"No still photos for {letter!r}")
        still = int(generator.choice(frames.stills[letter]))
        # A hand that was away appears in its pose at once. Otherwise it arrives after a movement.
        appears = now if previous < 0 else None
        if position and text[position - 1] == letter:
            still = previous
            add(previous, previous, generator.uniform(130, 350), drift + generator.choice([-1, 1]) * generator.uniform(0.5, 1.5))
        else:
            add(previous, still, generator.uniform(100, 350), drift + generator.normal(0, 0.15))
        begin = now if appears is None else appears
        add(still, still, float(np.exp(generator.uniform(*np.log(hold_ms)))), drift)
        marks.append((letter, begin, now))
        previous = still
    times = frame_times(now, generator, interval, jitter)
    first, second = np.full(len(times), -1), np.full(len(times), -1)
    blend, shift = np.zeros(len(times), dtype=np.float32), np.zeros((len(times), 2), dtype=np.float32)
    for start, duration, a, b, shift_from, shift_to in segments:
        inside = (times >= start) & (times < start + duration + (FRAME_MS if isinstance(a, np.ndarray) else 0))
        progress = (times[inside] - start) / max(duration, 1e-6)
        if isinstance(a, np.ndarray):
            first[inside] = second[inside] = a[np.abs(b[None] - (times[inside] - start)[:, None]).argmin(axis=1)]
            shift[inside, 0] = shift_from
            continue
        if a < 0 or b < 0:
            a = b = a if (a >= 0 and b < 0) else b
        first[inside], second[inside] = a, b
        # Hands speed up and slow down between poses.
        blend[inside] = progress * progress * (3 - 2 * progress) if a != b else 0
        shift[inside, 0] = shift_from + (shift_to - shift_from) * progress
    sample = Sample(first, second, blend, times, text, shift, marks)
    empty = np.full(tail, -1)
    ending = Sample(empty, empty, np.zeros(tail, dtype=np.float32), FRAME_MS * np.arange(tail), "")
    return join([sample, ending], separator="") if tail else sample


def random_text(generator: np.random.Generator, words: list[str], random_share: float, alphabet: str) -> str:
    """Real words, or random letters so that the model cannot rely on spelling habits."""
    parts = []
    for _ in range(generator.integers(1, 4)):
        if generator.random() < random_share:
            word = "".join(generator.choice(list(alphabet), generator.integers(1, 7)))
            if len(word) > 1 and generator.random() < 0.3:
                at = generator.integers(len(word) - 1)
                word = word[:at + 1] + word[at] + word[at + 2:]
            parts.append(word)
        else:
            parts.append(words[generator.integers(len(words))][:10])
    return " ".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sets", nargs="*", default=["train", "validation", "test", "signn"])
    for name in parser.parse_args().sets:
        prepare_set(PROCESSED / name, PREPARED / name)
        print("prepared", name, flush=True)
    stills = right_hand_stills(load_prepared(PREPARED / "train"))
    np.savez_compressed(PREPARED / "stills.npz", **stills)
    print({name: int(stills[name].sum()) for name in ("train", "validation", "test")})


if __name__ == "__main__":
    main()
