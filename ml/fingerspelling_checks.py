"""Check FSboard's stored landmarks against its videos, and Python against the browser.

"stored" shows why the published hand landmarks are not used. "browser" runs the
same video frames through the page's recognizer and through Python.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import io
import json
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image

if __package__:
    from . import asl_model as asl, evaluate_browser, fingerspelling_data as fs
else:
    import asl_model as asl
    import evaluate_browser
    import fingerspelling_data as fs

REPORTS = asl.ROOT.parent / "reports/fingerspelling-data"
SHARDS = {"train": 100, "validation": 20, "test": 20}
# Values 0 to 22 of the original x0, y0, z0, x1, ... list survive: points 0 to 6, and x and y of point 7.
SURVIVING_VALUES = 23
SURVIVING_POINTS = 7
SHIFTS = (-30, -3, -2, -1, 0, 1, 2, 3, 30)


# Reading the stored files: Arrow files with one serialized tf.train.SequenceExample per clip


def varint(data, at: int) -> tuple[int, int]:
    value = shift = 0
    while True:
        byte = data[at]
        at += 1
        value |= (byte & 127) << shift
        shift += 7
        if byte < 128:
            return value, at


def protobuf_fields(data):
    """Yield (field number, value) from one protobuf message."""
    at = 0
    while at < len(data):
        key, at = varint(data, at)
        if key & 7 == 2:
            length, at = varint(data, at)
            yield key >> 3, data[at:at + length]
            at += length
        elif key & 7 == 0:
            value, at = varint(data, at)
            yield key >> 3, value
        elif key & 7 == 5:
            yield key >> 3, data[at:at + 4]
            at += 4
        else:
            raise ValueError(f"Unexpected protobuf wire type {key & 7}")


def feature_values(data):
    """Decode a tf.train.Feature into bytes, floats, or integers. An empty feature gives None."""
    for kind, content in protobuf_fields(data):
        values = [value for _, value in protobuf_fields(content)]
        if kind == 1:
            return [bytes(value) for value in values]
        if kind == 2:
            return np.frombuffer(b"".join(values), "<f4")
        numbers = []
        for value in values:
            at = 0
            while not isinstance(value, int) and at < len(value):
                number, at = varint(value, at)
                numbers.append(number)
            if isinstance(value, int):
                numbers.append(value)
        return numbers
    return None


def parse_sequence_example(content: bytes) -> tuple[dict, dict]:
    """Return the clip's own values, and its per-frame timestamps and hand values."""
    context, lists = {}, {}
    for number, group in protobuf_fields(memoryview(content)):
        for _, entry in protobuf_fields(group):
            pair = dict(protobuf_fields(entry))
            name = bytes(pair[1]).decode()
            if number == 1:
                context[name] = feature_values(pair[2])
            elif name == "timestamp" or name.endswith("_hand"):
                lists[name] = [feature_values(feature) for _, feature in protobuf_fields(pair[2])]
    return context, lists


def stored_clips(path: Path):
    import pyarrow

    with pyarrow.memory_map(str(path)) as source, pyarrow.ipc.open_file(source) as reader:
        for number in range(reader.num_record_batches):
            for value in reader.get_batch(number).column(0):
                yield parse_sequence_example(value.as_py())


def is_shifted(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> bool:
    """True if y is x moved by one value and z is x moved by two: one x0, y0, z0, x1, ... list read without a stride."""
    return bool((x[1:] == y[:-1]).all() and (y[1:] == z[:-1]).all())


def recovered_points(x: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Put the surviving values back in order. Returns the first 7 points; the other 14 are not in the file."""
    values = np.concatenate([x, z[-2:]])
    return values[:3 * SURVIVING_POINTS].reshape(SURVIVING_POINTS, 3)


def read_stored(path: Path) -> dict[str, dict]:
    """Keep one shard's hands, and count how many frames have the shifted layout."""
    clips = {}
    for context, lists in stored_clips(path):
        clip = {"signer": context["signer_id"][0].decode(), "time_ms": np.ravel(lists["timestamp"]) / 1000, "shifted": Counter()}
        for side in fs.SIDES:
            hand = f"{side.lower()}_hand"
            clip[side] = {}
            for frame, (x, y, z) in enumerate(zip(lists[f"x_{hand}"], lists[f"y_{hand}"], lists[f"z_{hand}"], strict=True)):
                if x is not None:
                    clip[side][frame] = (x, y, z)
                    clip["shifted"][is_shifted(x, y, z)] += 1
        clips[video_key(context["video_name"][0].decode())] = clip
    return clips


def video_key(name: str) -> str:
    """Stored names give times in seconds ("..._48.744_51.283.mp4"), and video files in milliseconds."""
    *stem, start, end = name.removesuffix(".mp4").split("_")
    return "_".join([*stem, *(str(round(1000 * float(time))) for time in (start, end))]) + ".mp4"


# Comparing stored landmarks with landmarks read from the same video


def point_errors(row: dict, points: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Distance in the image between matching points, as a share of the reference hand's palm length."""
    size = np.asarray([row["width"], row["height"]])
    palm = np.linalg.norm((reference[9, :2] - reference[0, :2]) * size)
    return np.linalg.norm((points[:, :2] - reference[:len(points), :2]) * size, axis=1) / palm


def stored_frames(row: dict, clip: dict, stored: dict, shift: int = 0) -> np.ndarray:
    """Return the stored frame shown at the time of each video frame, or -1.

    Stored landmarks start where the annotation starts. The video starts earlier.
    """
    times = stored["time_ms"] - stored["time_ms"][0] + row["signing_ms"][0]
    nearest = np.abs(times[None] - clip["time_ms"][:, None]).argmin(1)
    frames = np.where(np.abs(times[nearest] - clip["time_ms"]) <= 25, nearest + shift, -1)
    return np.where((frames >= 0) & (frames < len(times)), frames, -1)


def compare_clip(row: dict, clip: dict, stored: dict, shift: int = 0) -> dict:
    """Match each hand read from the video to the stored hand with the nearest wrist in the same frame."""
    frames = stored_frames(row, clip, stored, shift)
    result = {"recovered": [], "as_published": [], "one_second_apart": [], "sides": Counter(), "depth": []}
    hands_per_frame = np.bincount(clip["hand_frame"], minlength=row["frames"])
    later = {int(frame): hand for hand, frame in enumerate(clip["hand_frame"])}
    for hand, position in enumerate(clip["hand_frame"]):
        frame, reference = int(frames[position]), clip["image"][hand]
        candidates = []
        for side in fs.SIDES:
            if frame in stored[side]:
                x, y, z = stored[side][frame]
                candidates.append((float(point_errors(row, recovered_points(x, z)[:1], reference)[0]), side, x, y, z))
        if not candidates:
            continue
        _, side, x, y, z = min(candidates, key=lambda entry: entry[0])
        points = recovered_points(x, z)
        result["recovered"].append(point_errors(row, points, reference))
        result["as_published"].append(point_errors(row, np.column_stack([x, y]), reference))
        result["depth"].append(np.column_stack([points[1:, 2], reference[1:SURVIVING_POINTS, 2]]))
        if int(position) + 15 in later:
            result["one_second_apart"].append(point_errors(row, points, clip["image"][later[int(position) + 15]]))
        if len(candidates) == 1 and hands_per_frame[position] == 1:
            result["sides"][f"video {fs.SIDES[clip['side'][hand]].lower()}, stored {side.lower()}"] += 1
    covered = frames[frames >= 0]
    result["hand_in_video"] = (hands_per_frame > 0)[frames >= 0]
    result["hand_stored"] = np.asarray([any(int(frame) in stored[side] for side in fs.SIDES) for frame in covered], bool)
    result["stored_side"] = max(fs.SIDES, key=lambda side: len(stored[side])).lower()
    return result


def distribution(errors: list[np.ndarray]) -> dict:
    values = np.concatenate([np.ravel(error) for error in errors])
    return {"median": round(float(np.median(values)), 6), "p90": round(float(np.percentile(values, 90)), 6),
            "p99": round(float(np.percentile(values, 99)), 6), "points": len(values)}


def comparison_summary(pairs: list[tuple[dict, dict]]) -> dict:
    """Join the comparisons of several clips. Errors are shares of the palm length (wrist to middle knuckle)."""
    sides = sum((result["sides"] for _, result in pairs), Counter())
    video, stored = (np.concatenate([result[name] for _, result in pairs]) for name in ("hand_in_video", "hand_stored"))
    depth = np.concatenate([part for _, result in pairs for part in result["depth"]])
    return {
        "clips": len(pairs), "signers": len({row["signer"] for row, _ in pairs}),
        "hands_compared": sum(len(result["recovered"]) for _, result in pairs),
        "error_points_0_to_6_after_reordering": distribution([error for _, result in pairs for error in result["recovered"]]),
        "error_points_0_to_6_one_second_apart": distribution([error for _, result in pairs for error in result["one_second_apart"]]),
        "error_all_points_as_published": distribution([error for _, result in pairs for error in result["as_published"]]),
        "depth_correlation_points_1_to_6": round(float(np.corrcoef(depth.T)[0, 1]), 4),
        "sides_when_each_found_one_hand": dict(sides),
        "frames": len(video), "share_with_hand_in_video": round(float(video.mean()), 4), "share_with_hand_stored": round(float(stored.mean()), 4),
        "share_with_hand_in_both": round(float((video & stored).mean()), 4),
    }


def finished_clips(data: Path) -> dict[str, tuple[dict, dict]]:
    """Every clip read so far, by name."""
    parts = data / "parts" / fs.EXTRACTION_VERSION
    return {row["clip"]: (row, clip) for path in sorted(parts.glob("*.npz")) for row, clip in fs.load_part(path)}


def check_stored(data: Path, clips_per_split: int, report_path: Path) -> None:
    lists = fs.load_metadata(data)
    report = {"shards": {}}
    sample, processed, shifted_errors = [], [], defaultdict(list)
    finished = finished_clips(data)
    with asl.HandExtractor() as extractor, tempfile.TemporaryDirectory() as folder:
        for split, count in SHARDS.items():
            name = f"daun_v3-{split}.arrow-00000-of-{count:05d}"
            path = data / "raw/shards" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                fs.download_file(fs.FSBOARD, f"daun_v3/landmarks/{name}", path)
            stored = read_stored(path)
            shifted = sum((clip["shifted"] for clip in stored.values()), Counter())
            report["shards"][name] = {
                "clips": len(stored), "signers": len({clip["signer"] for clip in stored.values()}),
                "hand_frames": sum(shifted.values()), "hand_frames_with_shifted_layout": shifted[True],
            }
            jobs = {job["clip"]: job for job in fs.to_jobs("daun_v3", split, lists["daun_v3", split])}
            by_signer = defaultdict(list)
            for clip in sorted(stored):
                if any(character.isalpha() for character in jobs[clip]["phrase"]):
                    by_signer[jobs[clip]["signer"]].append(clip)
            signers = sorted(by_signer)
            for signer in signers[::max(1, len(signers) // clips_per_split)][:clips_per_split]:
                job = jobs[by_signer[signer][0]]
                video = fs.download_video(job, Path(folder))
                clip = fs.extract_clip(video, extractor)
                video.unlink()
                row = job | {"width": clip["width"], "height": clip["height"], "frames": len(clip["frame"])}
                sample.append((row, compare_clip(row, clip, stored[job["clip"]])))
                for shift in SHIFTS:
                    shifted_errors[shift] += compare_clip(row, clip, stored[job["clip"]], shift)["recovered"]
            processed += [(row, compare_clip(row, clip, stored[name])) for name, (row, clip) in finished.items() if name in stored]
    report |= {
        "values_stored_per_hand": SURVIVING_VALUES, "values_needed_per_hand": 63,
        "sample": comparison_summary(sample),
        # The best agreement must be within a frame of 0, or the two sources are not aligned in time.
        "sample_median_error_by_frame_shift": {str(shift): distribution(shifted_errors[shift])["median"] for shift in SHIFTS},
        "sample_clips": [
            {"clip": row["clip"], "split": row["split"], "hands": len(result["recovered"])}
            | {name: distribution(result[name])["median"] for name in ("recovered", "one_second_apart", "as_published") if result[name]}
            for row, result in sample
        ],
    }
    if processed:
        pairs = [(row, result) for row, result in processed if result["recovered"]]
        sides = Counter()
        for row, result in processed:
            side, _ = fs.signing_hand(row, finished[row["clip"]][1])
            sides[f"video {'none' if side is None else fs.SIDES[side].lower()}, stored {result['stored_side']}"] += 1
        report["processed_clips_in_these_shards"] = comparison_summary(pairs) | {"signing_hand": dict(sides)}
    asl.write_json(report_path, report)
    print(json.dumps(report, indent=2))


# Comparing Python with the browser on the same frames

# Each row number is clip * 100000 + frame, so one clip is one video session.
PAGE = """<!doctype html><meta charset="utf-8"><title>Landmark comparison</title>
<script src="/hand-features.js"></script><script src="/hand-recognizer.js"></script>
<script src="/classifier/letter-classifier.js"></script><script src="/classifier/letter-recognizer.js"></script>
<script type="module">
import { HandLandmarker } from "/vendor/mediapipe/vision_bundle.mjs";
const send = body => fetch("/results", { method: "POST", body: JSON.stringify(body) });
try {
  // Keep the world landmarks that the recognizer does not return.
  let last;
  const detect = HandLandmarker.prototype.detect;
  HandLandmarker.prototype.detect = function (...inputs) { return last = detect.apply(this, inputs); };
  const recognizer = await loadLetterRecognizer();
  const canvas = document.createElement("canvas");
  const context = canvas.getContext("2d");
  const results = [];
  for (const row of (await (await fetch("/rows")).json()).rows) {
    const image = await createImageBitmap(await (await fetch(`/images/${row}`)).blob());
    canvas.width = image.width;
    canvas.height = image.height;
    context.drawImage(image, 0, 0);
    const { letter, hands } = recognizer.recognize(canvas, { videoSession: Math.floor(row / 100000) });
    results.push({
      row, letter, hands: hands.map(points => points.map(({ x, y }) => [x, y])),
      world: last.worldLandmarks.map(points => points.map(({ x, y, z }) => [x, y, z])),
      sides: last.handedness.map(([side]) => side.categoryName)
    });
  }
  await send({ results, userAgent: navigator.userAgent });
} catch (error) {
  await send({ error: String(error?.stack || error) });
}
</script>"""


def check_browser(data: Path, clip_count: int, report_path: Path) -> None:
    """Run validation clips through the page's recognizer and through Python, and compare both with the dataset.

    Takes one clip from each of several signers, and the four clips where most
    frames show two hands or only the hand that is not signing.
    """
    dataset_rows, arrays = fs.load_set(data / "processed/validation")
    dataset_rows = {row["clip"]: row for row in dataset_rows}
    jobs, hard = {}, []
    for job in fs.fsboard_jobs(fs.load_metadata(data))["daun_v3", "validation"]:
        jobs.setdefault(job["signer"], job)
        row = dataset_rows[job["clip"]]
        frames = slice(row["start"], row["start"] + row["frames"])
        signing = np.isfinite(arrays["world"][frames, 0, 0])
        hard.append((int((arrays["hands"][frames] != signing).sum()), job["clip"], job))
    chosen = list(jobs.values())[:clip_count]
    names = {job["clip"] for job in chosen}
    chosen += [job for _, name, job in sorted(hard, key=lambda entry: entry[:2], reverse=True) if name not in names][:4]
    images, python, rows, clip_keys = {}, {}, [], defaultdict(list)
    model = asl.load_model()
    with asl.HandExtractor() as extractor, tempfile.TemporaryDirectory() as folder:
        for number, job in enumerate(chosen):
            video = fs.download_video(job, Path(folder))
            hands = fs.LiveHands(extractor.detector, extractor.mp)
            for position, (_, _, pixels) in enumerate(fs.read_frames(video, [])):
                key = number * 100000 + position
                content = io.BytesIO()
                Image.fromarray(pixels).save(content, "PNG")
                images[key], python[key] = content.getvalue(), hands.read(pixels)
                rows.append((key, pixels.shape[1], pixels.shape[0]))
                clip_keys[job["clip"]].append(key)
            video.unlink()
    received = evaluate_browser.run_browser(images, 600, page=PAGE)
    results = {result["row"]: result for result in received["results"]}
    counts, image_errors, world_errors, sides, letters = Counter(), [], [], Counter(), Counter()
    for key, width, height in rows:
        _, python_sides, points, world = python[key]
        browser = results[key]
        counts[f"python {len(python_sides)} hands, browser {len(browser['hands'])} hands"] += 1
        letter = "REJECT"
        if len(world) == 1:
            features = asl.normalize_landmarks(world[0])
            letter = str(asl.model_predictions(model["model"], features[None], model["metadata"]["threshold"])[0][0])
        letters[letter == (browser["letter"] or "REJECT")] += 1
        if len(world) == len(browser["world"]) == 1:
            image_errors.append(point_errors({"width": width, "height": height}, np.asarray(browser["hands"][0]), points[0]))
            difference = np.linalg.norm(np.asarray(browser["world"][0]) - world[0], axis=1)
            world_errors.append(difference / np.linalg.norm(world[0][9] - world[0][0]))
            sides[fs.SIDES[python_sides[0][0]] == browser["sides"][0]] += 1
    dataset_errors, dataset_counts = [], Counter()
    for name, keys in clip_keys.items():
        row = dataset_rows[name]
        worlds = fs.page_world(row, arrays)
        for position, key in enumerate(keys):
            browser, world = results[key], worlds[position]
            dataset_counts["same_number_of_hands"] += len(browser["hands"]) == int(arrays["hands"][row["start"] + position])
            usable = bool(np.isfinite(world).all())
            dataset_counts["single_hand_in_both"] += usable and len(browser["world"]) == 1
            letter = "REJECT"
            if usable:
                features = asl.normalize_landmarks(world)
                letter = str(asl.model_predictions(model["model"], features[None], model["metadata"]["threshold"])[0][0])
            dataset_counts["same_letter_decision"] += letter == (browser["letter"] or "REJECT")
            if usable and len(browser["world"]) == 1:
                difference = np.linalg.norm(np.asarray(browser["world"][0]) - world, axis=1)
                dataset_errors.append(difference / np.linalg.norm(world[9] - world[0]))
    report = {
        "clips": [job["clip"] for job in chosen], "signers": len({job["signer"] for job in chosen}), "frames": len(rows),
        "hands_found": dict(counts),
        "image_error_in_palm_lengths": distribution(image_errors), "world_error_in_palm_lengths": distribution(world_errors),
        "same_side": sides[True], "different_side": sides[False],
        "same_letter_decision": letters[True], "different_letter_decision": letters[False],
        "letters_accepted_in_browser": sum(result["letter"] is not None for result in results.values()),
        "dataset_against_browser": dict(dataset_counts) | {"world_error_in_palm_lengths": distribution(dataset_errors)},
        "user_agent": received["userAgent"],
        "note": "Dataset video frames, not live webcam results.",
    }
    asl.write_json(report_path, report)
    print(json.dumps(report, indent=2))


def write_camera_clip(data: Path, names: list[str], path: Path) -> None:
    """Join validation videos into one clip for Chrome's fake camera, each followed by 1.5 seconds of black.

    For scripts/browser_check.mjs --spell. Delete the file afterwards and do not commit it: it shows a person.
    """
    import av

    jobs = {job["clip"]: job for job in fs.fsboard_jobs(fs.load_metadata(data))["daun_v3", "validation"]}
    width, height = 360, 640
    with tempfile.TemporaryDirectory() as folder, path.open("wb") as output:
        output.write(f"YUV4MPEG2 W{width} H{height} F30:1 Ip A1:1 C420jpeg\n".encode())
        black = Image.new("YCbCr", (width, height), (16, 128, 128))
        for name in names:
            frames = []
            with av.open(str(fs.download_video(jobs[name], Path(folder)))) as video:
                for frame in video.decode(video=0):
                    pixels = np.rot90(frame.to_ndarray(format="rgb24"), frame.rotation // 90)
                    frames.append(Image.fromarray(np.ascontiguousarray(pixels)).resize((width, height)).convert("YCbCr"))
            for image in frames + [black] * 45:
                luma, blue, red = image.split()
                half = (width // 2, height // 2)
                output.write(b"FRAME\n" + luma.tobytes() + blue.resize(half).tobytes() + red.resize(half).tobytes())
    print(f"Saved {path}. Do not commit it: it shows a person.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("stored", "browser", "camera-clip"))
    parser.add_argument("--data", type=Path, default=fs.DATA)
    parser.add_argument("--clips", type=int, help="clips per split for stored (default 5), or in total for browser (default 8)")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--names", nargs="+", default=[], help="validation clips to join for camera-clip")
    parser.add_argument("--output", type=Path, help="where camera-clip writes the video")
    arguments = parser.parse_args()
    if arguments.command == "camera-clip":
        write_camera_clip(arguments.data, arguments.names, arguments.output)
    elif arguments.command == "stored":
        check_stored(arguments.data, arguments.clips or 5, arguments.report or REPORTS / "stored-landmarks.json")
    else:
        check_browser(arguments.data, arguments.clips or 8, arguments.report or REPORTS / "browser-comparison.json")


if __name__ == "__main__":
    main()
