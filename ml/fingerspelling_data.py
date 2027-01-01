"""Build hand-landmark sequences from FSboard and SigNN videos.

The browser runs MediaPipe Hand Landmarker, so the same model reads the videos
here, with the page's frame size, frame rate, and retry rule. Videos are
downloaded a few at a time and deleted after extraction.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from contextlib import contextmanager
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from urllib.parse import quote
import zipfile

import numpy as np
from PIL import Image, ImageOps

if __package__:
    from . import asl_model as asl
else:
    import asl_model as asl

DATA = asl.ROOT / "data/fingerspelling"
REPORT = asl.ROOT.parent / "reports/fingerspelling-data/summary.json"
KAGGLE = "https://www.kaggle.com/api/v1/datasets"
FSBOARD = "googleai/fsboard"
SIGNN = "signnteam/asl-sign-language-alphabet-videos-j-z"
# daun_v3 has URLs, addresses, phone numbers, and names. dmk_v3 has everyday phrases, for training only.
METADATA = (("daun_v3", "train"), ("daun_v3", "validation"), ("daun_v3", "test"), ("dmk_v3", "train"))
SPLITS = ("train", "validation", "test")
# Most clips to take from one signer, so that frequent signers do not dominate.
QUOTAS = {("daun_v3", "train"): 300, ("dmk_v3", "train"): 100, ("daun_v3", "validation"): 300, ("daun_v3", "test"): 300}
RARE_LETTERS = frozenset("jqxz")
# The page shrinks frames to 640 pixels and reads at most one every 66 ms.
FRAME_SIZE = 640
FRAME_INTERVAL_MS = 1000 / 15
PASSES = ("none", "plain", "padded", "tinted")
SIDES = ("Left", "Right")
# Change this when extraction changes, so that old parts are not reused.
EXTRACTION_VERSION = "hand-landmarker-640px-15fps-live-retry-v1"
CLIPS_PER_PART = 25
SEED = "fingerspelling-v1"


def curl(url: str, path: Path) -> int:
    """Download one file and return the HTTP status. The system Python may lack CA certificates."""
    path.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        ["curl", "-sSL", "--retry", "5", "--retry-all-errors", "--connect-timeout", "30", "--max-time", "1800",
         "-o", str(path), "-w", "%{http_code}", url],
        capture_output=True, text=True,
    )
    if result.returncode:
        raise RuntimeError(f"Download failed for {url}: {result.stderr.strip()}")
    return int(result.stdout)


def download_file(dataset: str, name: str, path: Path) -> None:
    partial = path.with_name(path.name + ".part")
    status = curl(f"{KAGGLE}/download/{dataset}/{quote(name, safe='')}", partial)
    if status != 200:
        partial.unlink(missing_ok=True)
        raise RuntimeError(f"HTTP {status} for {dataset}/{name}")
    partial.replace(path)


# Folders this script replaces or deletes carry this file, so that it never removes anything else.
OWNED = ".made-by-fingerspelling-data"


def make_owned(folder: Path) -> Path:
    folder.mkdir(parents=True)
    (folder / OWNED).touch()
    return folder


def remove_owned(folder: Path) -> None:
    if not folder.exists():
        return
    if folder.is_symlink() or not (folder / OWNED).is_file():
        raise SystemExit(f"{folder} was not made by this script. Move it away or choose another --data folder.")
    shutil.rmtree(folder)


# Choosing clips


def load_metadata(data: Path) -> dict[tuple[str, str], list[dict]]:
    """Return the FSboard clip lists, downloading them once."""
    lists = {}
    for study, split in METADATA:
        path = data / f"raw/metadata/{study}-{split}.json"
        if not path.exists():
            download_file(FSBOARD, f"{study}/metadata/{study}-{split}.json", path)
        lists[study, split] = json.loads(path.read_text())
    return lists


def check_signers(lists: dict[tuple[str, str], list[dict]]) -> dict[str, set[str]]:
    signers = defaultdict(set)
    for (_, split), clips in lists.items():
        signers[split].update(clip["signerId"] for clip in clips)
    for split in signers:
        for other in signers:
            if split < other and signers[split] & signers[other]:
                raise ValueError(f"Signers appear in both {split} and {other}")
    return dict(signers)


def choose_clips(clips: list[dict], quota: int, prefer_rare: bool) -> list[dict]:
    """Take up to quota clips per signer in a fixed random order.

    Phrases without letters (phone numbers) are left out. With prefer_rare,
    every other clip has J, Q, X, or Z until the signer has no more of them.
    Raising the quota keeps the clips and the order already chosen.
    """
    by_signer = defaultdict(list)
    for clip in clips:
        if any(character.isalpha() for character in clip["phrase"]):
            by_signer[clip["signerId"]].append(clip)
    ranked = []
    for signer, own in by_signer.items():
        own.sort(key=lambda clip: hashlib.md5(f"{SEED}/{clip['clipFilename']}".encode()).digest())
        if prefer_rare:
            groups = ([], [])
            for clip in own:
                groups[not RARE_LETTERS & set(clip["phrase"])].append(clip)
            order = {id(clip): (place, group) for group in (0, 1) for place, clip in enumerate(groups[group])}
            own.sort(key=lambda clip: order[id(clip)])
        ranked += [(rank, signer, clip) for rank, clip in enumerate(own[:quota])]
    ranked.sort(key=lambda entry: entry[:2])
    return [clip for _, _, clip in ranked]


def to_jobs(study: str, split: str, clips: list[dict]) -> list[dict]:
    return [
        {
            "clip": clip["clipFilename"], "source": study, "split": split, "signer": clip["signerId"],
            "phrase": clip["phrase"], "dataset": FSBOARD, "bytes": clip["clipFileSize"], "md5": clip["clipFileMd5"],
            "file": f"{study}/video_clips/{study}-{split}/{clip['clipFilename']}",
            # The phrase was signed between these times. The video has a margin on both sides.
            "signing_ms": [
                round(1000 * (clip["annotationStartTimeS"] - clip["clipStartTimeS"])),
                round(1000 * (clip["annotationEndTimeS"] - clip["clipStartTimeS"])),
            ],
        }
        for clip in clips
    ]


def fsboard_jobs(lists: dict[tuple[str, str], list[dict]]) -> dict[tuple[str, str], list[dict]]:
    return {
        (study, split): to_jobs(study, split, choose_clips(lists[study, split], quota, prefer_rare=split == "train"))
        for (study, split), quota in QUOTAS.items()
    }


def signn_jobs(data: Path) -> list[dict]:
    """List every SigNN video. The dataset names no signers, so the clips get no split."""
    path = data / "raw/metadata/signn.json"
    if not path.exists():
        files, token = [], ""
        while True:
            page = path.with_name("signn-page.json")
            url = f"{KAGGLE}/list/{SIGNN}?pageSize=200" + (f"&pageToken={quote(token, safe='')}" if token else "")
            if curl(url, page) != 200:
                raise RuntimeError("Could not list the SigNN files")
            content = json.loads(page.read_text())
            page.unlink()
            files += [{"name": entry["name"], "bytes": entry["totalBytes"]} for entry in content["datasetFiles"]]
            token = content.get("nextPageTokenNullable")
            if not token:
                break
        path.write_text(json.dumps(files, indent=1) + "\n")
    jobs = []
    for entry in sorted(json.loads(path.read_text()), key=lambda entry: entry["name"]):
        _, letter, name = entry["name"].split("/")
        jobs.append({
            "clip": f"{letter}/{name}", "source": "signn", "split": None, "signer": None, "phrase": letter.lower(),
            "dataset": SIGNN, "bytes": entry["bytes"], "md5": None, "file": entry["name"], "signing_ms": None,
        })
    return jobs


# Reading hands from videos


def time_slot(milliseconds: float) -> int:
    """Which 1/15 second a frame falls in. The quarter slot of slack absorbs timestamp jitter."""
    return int(milliseconds / FRAME_INTERVAL_MS + 0.25)


def decoded(video, stream, damaged: list):
    """Yield every readable frame. Some SigNN files have a damaged packet; note it and go on."""
    import av

    for packet in video.demux(stream):
        try:
            yield from packet.decode()
        except av.error.InvalidDataError as error:
            damaged.append(str(error))


def read_frames(path: Path, damaged: list):
    """Yield (frame number, milliseconds, RGB image) at the page's frame rate and size."""
    import av

    with av.open(str(path)) as video:
        stream = video.streams.video[0]
        stream.codec_context.thread_type = "NONE"  # Each worker process keeps to one core.
        first, previous = None, -1
        for index, frame in enumerate(decoded(video, stream, damaged)):
            time_ms = 1000 * frame.time
            first = time_ms if first is None else first
            slot = time_slot(time_ms - first)
            if slot <= previous:
                continue
            previous = slot
            # Shrinking during color conversion is several times faster than afterwards.
            scale = min(1, FRAME_SIZE / max(frame.width, frame.height))
            pixels = frame.reformat(
                width=max(1, round(frame.width * scale)), height=max(1, round(frame.height * scale)),
                format="rgb24", interpolation="AREA",
            ).to_ndarray()
            yield index, time_ms - first, np.ascontiguousarray(np.rot90(pixels, frame.rotation // 90))


class LiveHands:
    """Find hands like the page does in live video: one try, then one retry per frame.

    Matches detectWithRetries in frontend/hand-recognizer.js. Create a new
    session for every clip.
    """

    def __init__(self, detector, mediapipe):
        self.detector, self.mediapipe, self.tinted = detector, mediapipe, False

    def detect(self, pixels: np.ndarray):
        image = self.mediapipe.Image(image_format=self.mediapipe.ImageFormat.SRGB, data=np.ascontiguousarray(pixels))
        result = self.detector.detect(image)
        sides = [(SIDES.index(hand[0].category_name), hand[0].score) for hand in result.handedness]
        points = [[(point.x, point.y, point.z) for point in hand] for hand in result.hand_landmarks]
        world = [[(point.x, point.y, point.z) for point in hand] for hand in result.hand_world_landmarks]
        return sides, np.reshape(points, (-1, 21, 3)), np.reshape(world, (-1, 21, 3))

    def read(self, pixels: np.ndarray):
        """Return the pass that found hands, their sides and scores, and image and world landmarks."""
        sides, points, world = self.detect(pixels)
        if sides:
            return "plain", sides, points, world
        name = "tinted" if self.tinted else "padded"
        image = Image.fromarray(pixels)
        border = max(1, round(max(image.size) * asl.RETRY_PADDING))
        padded = ImageOps.expand(asl.tint_like_skin(image) if self.tinted else image, border=border, fill=(0, 0, 0))
        sides, points, world = self.detect(np.asarray(padded))
        if not sides:
            self.tinted = not self.tinted
            return "none", sides, points, world
        points[..., 0] = (points[..., 0] * padded.width - border) / image.width
        points[..., 1] = (points[..., 1] * padded.height - border) / image.height
        # MediaPipe scales z like x, by the image width.
        points[..., 2] *= padded.width / image.width
        return name, sides, points, world


def extract_clip(path: Path, extractor: asl.HandExtractor) -> dict:
    hands = LiveHands(extractor.detector, extractor.mp)
    clip = {name: [] for name in ("frame", "time_ms", "pass", "hand_frame", "side", "score", "image", "world")}
    size, damaged = (0, 0), []
    for position, (frame, time_ms, pixels) in enumerate(read_frames(path, damaged)):
        size = (pixels.shape[1], pixels.shape[0])
        name, sides, points, world = hands.read(pixels)
        clip["frame"].append(frame)
        clip["time_ms"].append(time_ms)
        clip["pass"].append(PASSES.index(name))
        for (side, score), hand, hand_world in zip(sides, points, world, strict=True):
            clip["hand_frame"].append(position)
            clip["side"].append(side)
            clip["score"].append(score)
            clip["image"].append(hand)
            clip["world"].append(hand_world)
    return {
        "width": size[0], "height": size[1], "damaged_packets": len(damaged),
        "frame": np.asarray(clip["frame"], np.int32), "time_ms": np.asarray(clip["time_ms"], np.float32),
        "pass": np.asarray(clip["pass"], np.uint8), "hand_frame": np.asarray(clip["hand_frame"], np.int32),
        "side": np.asarray(clip["side"], np.uint8), "score": np.asarray(clip["score"], np.float32),
        "image": np.asarray(clip["image"], np.float32).reshape(-1, 21, 3),
        "world": np.asarray(clip["world"], np.float32).reshape(-1, 21, 3),
    }


FRAME_ARRAYS = ("frame", "time_ms", "pass")
HAND_ARRAYS = ("hand_frame", "side", "score", "image", "world")


def save_part(path: Path, jobs: list[dict], clips: list[dict]) -> None:
    """Write one part in a single step, so that an interruption never leaves half a part."""
    rows = [
        {name: job[name] for name in ("clip", "source", "split", "signer", "phrase", "signing_ms")}
        | {name: clip[name] for name in ("width", "height", "damaged_packets")}
        | {"frames": len(clip["frame"]), "hands": len(clip["side"])}
        for job, clip in zip(jobs, clips, strict=True)
    ]
    arrays = {name: np.concatenate([clip[name] for clip in clips]) for name in FRAME_ARRAYS + HAND_ARRAYS}
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".tmp")
    with partial.open("wb") as handle:
        np.savez(handle, clips=json.dumps(rows), **arrays)
    partial.replace(path)


def load_part(path: Path) -> list[tuple[dict, dict]]:
    """Return (row, arrays) for every clip in a part."""
    with np.load(path, allow_pickle=False) as part:
        rows, arrays = json.loads(str(part["clips"])), {name: part[name] for name in FRAME_ARRAYS + HAND_ARRAYS}
    clips, frame, hand = [], 0, 0
    for row in rows:
        frames, hands = slice(frame, frame + row["frames"]), slice(hand, hand + row["hands"])
        clips.append((row, {name: arrays[name][frames] for name in FRAME_ARRAYS} | {name: arrays[name][hands] for name in HAND_ARRAYS}))
        frame, hand = frames.stop, hands.stop
    return clips


def download_video(job: dict, folder: Path) -> Path:
    path = folder / (hashlib.md5(job["file"].encode()).hexdigest() + Path(job["file"]).suffix)
    for _ in range(3):
        download_file(job["dataset"], job["file"], path)
        content = path.read_bytes()
        if content[:4] == b"PK\x03\x04":  # Kaggle compresses some single files.
            with zipfile.ZipFile(io.BytesIO(content)) as archive:
                content = archive.read(archive.infolist()[0])
            path.write_bytes(content)
        if len(content) == job["bytes"] and job["md5"] in (None, hashlib.md5(content).hexdigest()):
            return path
    raise RuntimeError(f"{job['file']} does not match its listed size or checksum")


def part_path(data: Path, jobs: list[dict]) -> Path:
    digest = hashlib.md5("\n".join(job["file"] for job in jobs).encode()).hexdigest()
    return data / "parts" / EXTRACTION_VERSION / f"{digest}.npz"


def part_is_current(data: Path, jobs: list[dict]) -> bool:
    """True if the part exists. A part whose clips or labels differ from the plan stops the run."""
    path = part_path(data, jobs)
    if not path.exists():
        return False
    with np.load(path, allow_pickle=False) as part:
        rows = json.loads(str(part["clips"]))
    names = ("clip", "source", "split", "signer", "phrase", "signing_ms")
    if [[row[name] for name in names] for row in rows] != [[job[name] for name in names] for job in jobs]:
        raise SystemExit(f"{path} does not match the clip list. Move it away and run extract again.")
    return True


def prepare_worker() -> None:
    """Leave the computer usable while the work runs."""
    os.nice(10)


def build_part(data: Path, jobs: list[dict]) -> tuple[int, int]:
    """Download, read, and delete one group of videos. Returns the clips and frames read."""
    path = part_path(data, jobs)
    folder = data / "videos" / path.stem
    try:
        # Two videos download while another one is read, so few are on disk at once.
        with ThreadPoolExecutor(2) as downloads, asl.HandExtractor() as extractor:
            waiting, clips = [], []
            for position in range(len(jobs)):
                while len(waiting) < 3 and position + len(waiting) < len(jobs):
                    waiting.append(downloads.submit(download_video, jobs[position + len(waiting)], folder))
                video = waiting.pop(0).result()
                clips.append(extract_clip(video, extractor))
                video.unlink()
        save_part(path, jobs, clips)
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    return len(clips), sum(len(clip["frame"]) for clip in clips)


def all_jobs(data: Path) -> list[dict]:
    """Every clip to read. Validation and test come first, then training clips in rounds over the signers."""
    lists = load_metadata(data)
    check_signers(lists)
    chosen = fsboard_jobs(lists)
    return [
        *signn_jobs(data), *chosen["daun_v3", "validation"], *chosen["daun_v3", "test"],
        *chosen["daun_v3", "train"], *chosen["dmk_v3", "train"],
    ]


def planned_parts(data: Path) -> list[list[dict]]:
    groups = defaultdict(list)
    for job in all_jobs(data):
        groups[job["source"], job["split"]].append(job)
    return [jobs[start:start + CLIPS_PER_PART] for jobs in groups.values() for start in range(0, len(jobs), CLIPS_PER_PART)]


@contextmanager
def only_one_run(data: Path):
    """Refuse a second run in the same folder. It would delete the first one's files."""
    data.mkdir(parents=True, exist_ok=True)
    with (data / "extract.lock").open("w") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise SystemExit("Another run is already working in this folder.")
        yield


def extract(data: Path, workers: int, limit: int | None = None, share: tuple[int, int] = (1, 1)) -> None:
    """Read every part that is not finished. share=(2, 15) takes the second of 15 equal shares."""
    number, shares = share
    parts = planned_parts(data)[number - 1::shares]
    missing = [jobs for jobs in parts if not part_is_current(data, jobs)]
    print(f"{len(parts) - len(missing)} of {len(parts)} parts are already done", flush=True)
    missing = missing[:limit]
    if not missing:
        return
    remove_owned(data / "videos")  # Left over from an interrupted run.
    make_owned(data / "videos")
    started, clips, failures = time.perf_counter(), 0, []
    with ProcessPoolExecutor(workers, initializer=prepare_worker) as pool:
        futures = {pool.submit(build_part, data, jobs): jobs for jobs in missing}
        for done, future in enumerate(as_completed(futures), 1):
            try:
                clips += future.result()[0]
            except Exception as error:  # Keep going; the next run retries this part.
                failures.append(f"{futures[future][0]['clip']}: {error}")
                print(f"Part failed: {failures[-1]}", flush=True)
            if done % 10 == 0 or done == len(missing):
                seconds = time.perf_counter() - started
                print(f"{done}/{len(missing)} parts, {clips:,} clips, {seconds / 60:.1f} min, {clips / seconds:.2f} clips/s", flush=True)
    remove_owned(data / "videos")
    if failures:
        raise SystemExit(f"{len(failures)} parts failed. Run the command again to retry them.")


# Choosing the signing hand and writing the dataset


def signing_hand(row: dict, clip: dict) -> tuple[int | None, np.ndarray]:
    """Return the signing side and, per frame, the index of the signing hand or -1.

    Hands are linked over time by position, because MediaPipe sometimes changes
    a hand's side for a few frames. The side seen in most frames is the signing one.
    """
    size = np.asarray([row["width"], row["height"]])
    centers = clip["image"][:, :, :2].mean(1) * size
    spans = np.linalg.norm((clip["image"][:, 9, :2] - clip["image"][:, 0, :2]) * size, axis=1)
    tracks = []
    for hand, frame in enumerate(clip["hand_frame"]):
        open_tracks = [
            (float(np.linalg.norm(centers[hand] - centers[track[-1]])), number)
            for number, track in enumerate(tracks)
            if 0 < clip["time_ms"][frame] - clip["time_ms"][clip["hand_frame"][track[-1]]] <= 1000
        ]
        distance, number = min(open_tracks, default=(np.inf, -1))
        if distance <= 2 * max(spans[hand], spans[tracks[number][-1]] if tracks else 0):
            tracks[number].append(hand)
        else:
            tracks.append([hand])
    chosen = np.full(row["frames"], -1)
    if not tracks:
        return None, chosen
    track_sides = [int(round(float(np.mean(clip["side"][track])))) for track in tracks]
    side = max((0, 1), key=lambda value: sum(len(track) for track, own in zip(tracks, track_sides) if own == value))
    # Where two tracks overlap, the longest one is written last and wins.
    for track, own in sorted(zip(tracks, track_sides), key=lambda entry: len(entry[0])):
        if own == side:
            chosen[clip["hand_frame"][track]] = track
    return side, chosen


def longest_missing_run(found: np.ndarray) -> int:
    """Most frames in a row without the signing hand, including the start and the end."""
    longest = current = 0
    for present in found:
        current = 0 if present else current + 1
        longest = max(longest, current)
    return longest


def assemble(data: Path, report_path: Path) -> None:
    """Join the finished parts into one folder per set and write the summary."""
    parts = planned_parts(data)
    missing = sum(not part_is_current(data, jobs) for jobs in parts)
    if missing:
        raise SystemExit(f"{missing} of {len(parts)} parts are missing. Run extract first.")
    sets = defaultdict(lambda: {"rows": [], "arrays": defaultdict(list), "frames": 0})
    for jobs in parts:
        for row, clip in load_part(part_path(data, jobs)):
            target = sets[row["split"] or row["source"]]
            side, chosen = signing_hand(row, clip)
            found = chosen >= 0
            image, world = (np.full((row["frames"], 21, 3), np.nan, np.float32) for _ in range(2))
            image[found], world[found] = clip["image"][chosen[found]], clip["world"][chosen[found]]
            inside = np.ones(row["frames"], bool)
            if row["signing_ms"]:
                inside = (clip["time_ms"] >= row["signing_ms"][0]) & (clip["time_ms"] <= row["signing_ms"][1])
            target["rows"].append({
                **{name: row[name] for name in ("clip", "source", "split", "signer", "phrase", "signing_ms", "width", "height", "damaged_packets")},
                "signing_hand": None if side is None else SIDES[side].lower(),
                "start": target["frames"], "frames": row["frames"], "frames_with_hand": int(found.sum()),
                "signing_frames": int(inside.sum()), "signing_frames_with_hand": int((inside & found).sum()),
                "longest_missing_run": longest_missing_run(found[inside]),
            })
            # The page reads any single hand, even one that is not the signing hand here.
            hands = np.bincount(clip["hand_frame"], minlength=row["frames"])
            other = np.flatnonzero((hands[clip["hand_frame"]] == 1) & ~found[clip["hand_frame"]])
            target["arrays"]["other_frame"].append((target["frames"] + clip["hand_frame"][other]).astype(np.int64))
            target["arrays"]["other_world"].append(clip["world"][other])
            target["frames"] += row["frames"]
            for name, values in (
                ("time_ms", clip["time_ms"]), ("frame", clip["frame"]), ("pass", clip["pass"]),
                ("hands", hands.astype(np.uint8)),
                ("image", image), ("world", world),
            ):
                target["arrays"][name].append(values)
    # Write and check everything next to the current dataset, and replace that only at the end.
    folder, partial, previous = (data / name for name in ("processed", "processed.tmp", "processed.old"))
    remove_owned(partial)
    make_owned(partial)
    for name, target in sets.items():
        (partial / name).mkdir()
        for array, values in target["arrays"].items():
            np.save(partial / name / f"{array}.npy", np.concatenate(values))
        (partial / name / "clips.json").write_text(json.dumps(target["rows"], indent=1) + "\n")
    staged_report = report_path.with_name(report_path.name + ".tmp")
    asl.write_json(staged_report, summarize(partial))
    if folder.exists():
        if not (folder / OWNED).is_file():
            raise SystemExit(f"{folder} was not made by this script. Move it away first.")
        remove_owned(previous)
        folder.replace(previous)
    partial.replace(folder)
    try:
        staged_report.replace(report_path)
    except OSError:  # Keep the dataset and its report in step.
        folder.replace(partial)
        if previous.exists():
            previous.replace(folder)
        raise
    remove_owned(previous)
    print(f"Saved {folder} and {report_path}")


def load_set(folder: Path) -> tuple[list[dict], dict[str, np.ndarray]]:
    """Open one processed set. A clip's frames are array[start:start + frames]; missing hands are NaN."""
    rows = json.loads((folder / "clips.json").read_text())
    return rows, {path.stem: np.load(path, mmap_mode="r") for path in sorted(folder.glob("*.npy"))}


def page_world(row: dict, arrays: dict[str, np.ndarray]) -> np.ndarray:
    """World landmarks of one clip as the page's letter classifier gets them: any single hand, and NaN otherwise.

    Use this to score the letter classifier. The world array holds the signing hand instead.
    """
    start, stop = row["start"], row["start"] + row["frames"]
    world = np.array(arrays["world"][start:stop])
    world[arrays["hands"][start:stop] != 1] = np.nan
    first, last = np.searchsorted(arrays["other_frame"], (start, stop))
    world[arrays["other_frame"][first:last] - start] = arrays["other_world"][first:last]
    return world


def ctc_length(phrase: str) -> int:
    """Fewest frames CTC needs: one per character and a blank between repeated ones."""
    return len(phrase) + sum(first == second for first, second in zip(phrase, phrase[1:]))


def summarize(folder: Path) -> dict:
    summary = {"extraction_version": EXTRACTION_VERSION, "sets": {}}
    signers = {}
    for path in sorted(entry for entry in folder.iterdir() if entry.is_dir()):
        rows, arrays = load_set(path)
        signers[path.name] = {row["signer"] for row in rows} - {None}
        frames, found = sum(row["frames"] for row in rows), sum(row["frames_with_hand"] for row in rows)
        inside, inside_found = (sum(row[name] for row in rows) for name in ("signing_frames", "signing_frames_with_hand"))
        characters = Counter("".join(row["phrase"] for row in rows))
        gaps = np.asarray([row["longest_missing_run"] for row in rows])
        coverage = np.asarray([row["signing_frames_with_hand"] / max(1, row["signing_frames"]) for row in rows])
        by_signer = defaultdict(list)
        for row in rows:
            by_signer[row["signer"]].append(row)
        summary["sets"][path.name] = {
            "clips": len(rows), "clips_by_source": dict(Counter(row["source"] for row in rows)),
            "signers": len(signers[path.name]) or None, "unique_phrases": len({row["phrase"] for row in rows}),
            "characters": sum(characters.values()), "letters_a_to_z": sum(count for key, count in characters.items() if key.isalpha()),
            "hours": round(sum(float(arrays["time_ms"][row["start"] + row["frames"] - 1]) for row in rows if row["frames"]) / 3.6e6, 2),
            "megabytes": round(sum(file.stat().st_size for file in path.iterdir()) / 1e6, 1),
            "frames": frames, "frames_with_signing_hand": found, "share_of_frames_with_signing_hand": round(found / frames, 4),
            "share_while_signing": round(inside_found / inside, 4),
            "frames_by_pass": {name: int((arrays["pass"] == number).sum()) for number, name in enumerate(PASSES)},
            "frames_with_one_hand_that_is_not_the_signing_hand": len(arrays["other_frame"]),
            "frames_with_two_hands": int((arrays["hands"] > 1).sum()),
            "clips_with_damaged_video": sum(row["damaged_packets"] > 0 for row in rows),
            "clips_without_any_hand": sum(not row["frames_with_hand"] for row in rows),
            "clips_with_hand_in_under_half_of_signing": int((coverage < 0.5).sum()),
            "clips_too_short_for_ctc": {
                "counting_frames_with_hand": sum(row["frames_with_hand"] < ctc_length(row["phrase"]) for row in rows),
                "counting_annotated_frames": sum(row["signing_frames"] < ctc_length(row["phrase"]) for row in rows),
                "counting_all_frames": sum(row["frames"] < ctc_length(row["phrase"]) for row in rows),
            },
            "clips_without_any_annotated_frame": sum(not row["signing_frames"] for row in rows),
            "longest_missing_run_while_signing_in_frames": {"median": float(np.median(gaps)), "p90": float(np.percentile(gaps, 90)), "max": float(gaps.max())},
            "clips_by_signing_hand": dict(Counter(str(row["signing_hand"]) for row in rows)),
            "characters_by_symbol": dict(sorted(characters.items())),
            "by_signer": {
                str(signer): {
                    "clips": len(own), "characters": sum(len(row["phrase"]) for row in own),
                    "hands": dict(Counter(str(row["signing_hand"]) for row in own)),
                    "share_while_signing": round(sum(row["signing_frames_with_hand"] for row in own) / max(1, sum(row["signing_frames"] for row in own)), 3),
                }
                for signer, own in sorted(by_signer.items(), key=lambda entry: str(entry[0]))
            },
        }
    summary["signers_in_two_splits"] = sorted(
        signer for first in SPLITS for second in SPLITS if first < second
        for signer in signers.get(first, set()) & signers.get(second, set())
    )
    if summary["signers_in_two_splits"]:
        raise ValueError("Signers overlap between splits")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "extract", "assemble", "build"), help="build runs extract and assemble")
    parser.add_argument("--data", type=Path, default=DATA, help="folder for downloads and results")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, help="read at most this many parts, for a trial run")
    parser.add_argument("--share", default="1/1", metavar="N/TOTAL", help="read one of several equal shares, to split the work over machines")
    parser.add_argument("--report", type=Path, default=REPORT)
    arguments = parser.parse_args()
    if arguments.command == "plan":
        groups = defaultdict(list)
        for job in all_jobs(arguments.data):
            groups[f"{job['source']} {job['split'] or ''}".strip()].append(job)
        for name, jobs in groups.items():
            print(f"{name}: {len(jobs):,} clips, {len({job['signer'] for job in jobs})} signers, {sum(job['bytes'] for job in jobs) / 1e9:.1f} GB of video")
    if arguments.command in ("extract", "build"):
        number, _, total = arguments.share.partition("/")
        with only_one_run(arguments.data):
            extract(arguments.data, arguments.workers, arguments.limit, (int(number), int(total)))
    if arguments.command in ("assemble", "build"):
        with only_one_run(arguments.data):
            assemble(arguments.data, arguments.report)


if __name__ == "__main__":
    main()
