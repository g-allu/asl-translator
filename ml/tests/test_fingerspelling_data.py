"""Fingerspelling data rules, tested with made-up clips and hands. No video or dataset is needed."""

import json
import struct

import numpy as np
import pytest

from ml import asl_model as asl
from ml import fingerspelling_checks as checks
from ml import fingerspelling_data as fs


def listed(signer, number, phrase):
    return {"signerId": signer, "clipFilename": f"{signer}_{number}.mp4", "phrase": phrase}


def hand(x=0.5, y=0.5):
    points = np.zeros((21, 3), np.float32)
    points[:, 0] = x + np.linspace(0, 0.05, 21)
    points[:, 1] = y - np.linspace(0, 0.1, 21)
    return points


def clip_of(frames, hands):
    """hands: (frame, side, x). Returns the row and arrays of one clip at 15 frames per second."""
    row = {
        "clip": "a.mp4", "source": "daun_v3", "split": "train", "signer": "s1", "phrase": "ab",
        "signing_ms": [0, 1000], "width": 360, "height": 640, "damaged_packets": 0, "frames": frames, "hands": len(hands),
    }
    return row, {
        "width": 360, "height": 640, "damaged_packets": 0,
        "frame": np.arange(frames, dtype=np.int32) * 2, "time_ms": np.arange(frames, dtype=np.float32) * 1000 / 15,
        "pass": np.ones(frames, np.uint8), "hand_frame": np.asarray([frame for frame, _, _ in hands], np.int32),
        "side": np.asarray([side for _, side, _ in hands], np.uint8), "score": np.ones(len(hands), np.float32),
        "image": np.asarray([hand(x) for _, _, x in hands], np.float32).reshape(-1, 21, 3),
        "world": np.asarray([hand(x) for _, _, x in hands], np.float32).reshape(-1, 21, 3),
    }


def test_clip_choice_is_balanced_and_keeps_earlier_clips_when_the_quota_grows():
    clips = [listed("s1", number, "main street") for number in range(20)]
    clips += [listed("s2", number, "oak") for number in range(3)] + [listed("s2", 9, "555-0100")]
    small, large = (fs.choose_clips(clips, quota, prefer_rare=False) for quota in (5, 8))
    assert [sum(clip["signerId"] == signer for clip in small) for signer in ("s1", "s2")] == [5, 3]
    assert all(clip["phrase"] != "555-0100" for clip in large)
    assert small == large[:len(small)]


def test_training_choice_alternates_rare_letters_until_they_run_out():
    clips = [listed("s1", number, "jazz" if number < 2 else "main") for number in range(10)]
    chosen = fs.choose_clips(clips, 6, prefer_rare=True)
    assert [clip["phrase"] for clip in chosen] == ["jazz", "main", "jazz", "main", "main", "main"]


def test_signers_in_two_splits_are_refused():
    lists = {("daun_v3", "train"): [listed("s1", 1, "a")], ("daun_v3", "test"): [listed("s1", 2, "b")]}
    with pytest.raises(ValueError, match="Signers"):
        fs.check_signers(lists)


@pytest.mark.parametrize("rate", [23.976, 29.97, 30, 60])
def test_frames_are_kept_at_fifteen_per_second_despite_jitter(rate):
    times = np.arange(int(rate * 10)) * 1000 / rate + np.random.default_rng(1).uniform(-1, 1, int(rate * 10))
    slots = [fs.time_slot(time) for time in times - times[0]]
    assert abs(len(set(slots)) - 150) <= 1
    if rate == 30:
        kept = [index for index, slot in enumerate(slots) if index == 0 or slot > slots[index - 1]]
        assert set(np.diff(kept)) == {2}


class FakePoint:
    def __init__(self, x, y, z):
        self.x, self.y, self.z = x, y, z


class FakeDetector:
    """Returns a hand in the middle of the image on the chosen calls."""

    def __init__(self, found_on):
        self.found_on, self.images = found_on, []

    def detect(self, image):
        self.images.append(image)
        found = len(self.images) in self.found_on
        points = [[FakePoint(0.5, 0.5, 0.1)] * 21] if found else []
        side = type("Side", (), {"category_name": "Right", "score": 0.9})()

        class Result:
            handedness, hand_landmarks, hand_world_landmarks = [[side]] if found else [], points, points
        return Result


class FakeMediaPipe:
    class ImageFormat:
        SRGB = 1

    @staticmethod
    def Image(image_format, data):
        return data


def test_live_retry_rule_matches_the_page():
    # Calls: plain+padded miss, plain+tinted miss, plain+padded hit, plain miss+padded hit, plain hit.
    detector = FakeDetector(found_on={6, 8, 9})
    hands = fs.LiveHands(detector, FakeMediaPipe)
    frame = np.full((40, 20, 3), 200, np.uint8)
    results = [hands.read(frame) for _ in range(5)]
    assert [name for name, *_ in results] == ["none", "none", "padded", "padded", "plain"]
    border = round(40 * asl.RETRY_PADDING)
    assert [image.shape[:2] for image in detector.images[:4]] == [(40, 20), (40 + 2 * border, 20 + 2 * border)] * 2
    middle = [image[40, 30].tolist() for image in (detector.images[1], detector.images[3])]
    assert middle[0] == [200] * 3 and middle[1] != [200] * 3  # The second retry is tinted.
    np.testing.assert_allclose(results[2][2][0][0], [0.5, 0.5, 0.1 * 60 / 20])


def test_parts_keep_every_clip_apart(tmp_path):
    first_row, first = clip_of(4, [(0, 1, 0.5), (2, 1, 0.5)])
    second_row, second = clip_of(3, [(1, 0, 0.2)])
    empty_row, empty = clip_of(2, [])
    fs.save_part(tmp_path / "part.npz", [first_row, empty_row, second_row], [first, empty, second])
    loaded = fs.load_part(tmp_path / "part.npz")
    assert [row["hands"] for row, _ in loaded] == [2, 0, 1]
    for (_, arrays), expected in zip(loaded, (first, empty, second)):
        for name in fs.FRAME_ARRAYS + fs.HAND_ARRAYS:
            np.testing.assert_array_equal(arrays[name], expected[name])
    assert not list(tmp_path.glob("*.tmp"))


def test_signing_hand_survives_a_wrong_side_and_a_second_hand():
    # The right hand signs at x 0.3. It is called left once. The left hand rests at x 0.8 in two frames.
    row, clip = clip_of(8, [(0, 1, 0.3), (1, 1, 0.3), (2, 0, 0.3), (3, 1, 0.3), (3, 0, 0.8), (4, 0, 0.8), (6, 1, 0.3)])
    side, chosen = fs.signing_hand(row, clip)
    assert fs.SIDES[side] == "Right"
    assert chosen.tolist() == [0, 1, 2, 3, -1, -1, 6, -1]


def test_clip_without_hands_has_no_signing_hand():
    side, chosen = fs.signing_hand(*clip_of(3, []))
    assert side is None and chosen.tolist() == [-1, -1, -1]


def test_ctc_length_counts_repeated_characters():
    assert [fs.ctc_length(phrase) for phrase in ("cat", "book", "aaa")] == [3, 5, 5]


def test_assemble_records_gaps_and_keeps_splits(tmp_path, monkeypatch):
    jobs, parts = [], []
    for number, split in enumerate(("train", "test")):
        row, clip = clip_of(5, [(0, 1, 0.3), (4, 1, 0.3)])
        job = row | {"split": split, "signer": f"s{number}", "file": f"{split}.mp4"}
        fs.save_part(fs.part_path(tmp_path, [job]), [job], [clip])
        jobs.append(job)
        parts.append([job])
    monkeypatch.setattr(fs, "planned_parts", lambda data: parts)
    fs.assemble(tmp_path, tmp_path / "summary.json")
    rows, arrays = fs.load_set(tmp_path / "processed/train")
    assert rows[0]["frames_with_hand"] == 2 and rows[0]["longest_gap_ms"] == pytest.approx(266.7, abs=0.1)
    assert np.isnan(arrays["world"][1:4]).all() and np.isfinite(arrays["world"][[0, 4]]).all()
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["signers_in_two_splits"] == []
    assert summary["sets"]["test"]["characters_by_symbol"] == {"a": 1, "b": 1}

    for job in jobs:  # The same signer in both splits must stop the build.
        fs.save_part(fs.part_path(tmp_path, [job]), [job | {"signer": "s0"}], [clip])
    with pytest.raises(ValueError, match="overlap"):
        fs.assemble(tmp_path, tmp_path / "summary.json")


def test_only_one_extraction_per_folder(tmp_path):
    with fs.only_one_run(tmp_path):
        with pytest.raises(SystemExit, match="already running"):
            with fs.only_one_run(tmp_path):
                pass


# Stored FSboard landmarks


def message(number, content):
    return bytes([number << 3 | 2]) + size(len(content)) + content


def size(value):
    output = b""
    while value > 127:
        output += bytes([value & 127 | 128])
        value >>= 7
    return output + bytes([value])


def entry(name, value):
    return message(1, message(1, name.encode()) + message(2, value))


def floats(values):
    return message(2, message(1, struct.pack(f"<{len(values)}f", *values)))


def stored_example(points):
    """Serialize one frame the way the published files have it: x, y, and z start one value apart."""
    values = points.reshape(-1)
    context = b"".join([
        entry("signer_id", message(1, message(1, b"s1"))),
        entry("video_name", message(1, message(1, b"s1_2_20220101_101010_1.5_82.mp4"))),
    ])
    lists = entry("timestamp", message(1, message(3, message(1, size(33472)))))
    for axis, name in enumerate("xyz"):
        lists += entry(f"{name}_right_hand", message(1, floats(values[axis:axis + 21])))
        lists += entry(f"{name}_left_hand", message(1, b""))
    return message(1, context) + message(2, lists)


def test_stored_landmarks_lose_two_thirds_of_each_hand(tmp_path):
    import pyarrow

    points = np.random.default_rng(1).random((21, 3)).astype(np.float32)
    table = pyarrow.table({"serialized": pyarrow.array([stored_example(points)], pyarrow.binary())})
    path = tmp_path / "shard"
    with pyarrow.OSFile(str(path), "wb") as sink, pyarrow.ipc.new_file(sink, table.schema) as writer:
        writer.write_table(table)
    clips = checks.read_stored(path)
    clip = clips["s1_2_20220101_101010_1500_82000.mp4"]
    x, y, z = clip["Right"][0]
    assert clip["Left"] == {} and clip["shifted"] == {True: 1} and clip["time_ms"].tolist() == [33.472]
    np.testing.assert_array_equal(checks.recovered_points(x, z), points[:7])
    assert len(np.unique(np.concatenate([x, y, z]))) == checks.SURVIVING_VALUES
    assert not checks.is_shifted(*points.T)


def test_stored_frames_start_at_the_annotation():
    row, clip = clip_of(6, [])
    row["signing_ms"] = [133, 300]
    stored = {"time_ms": 33.472 + np.arange(6) * 1000 / 30}
    assert checks.stored_frames(row, clip, stored).tolist() == [-1, -1, 0, 2, 4, -1]
