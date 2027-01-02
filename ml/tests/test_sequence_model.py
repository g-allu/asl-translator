"""Checks for the streaming sequence model. They need requirements-train.txt, but no dataset."""

import json
import math
import re
import shutil
import subprocess

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="needs ml/requirements-train.txt")

from ml import asl_model as asl
from ml import evaluate_sequence as evaluate
from ml import export_sequence_model as export
from ml import sequence_data as data
from ml import sequence_model as model
from ml import sequence_scores as scoring
from ml import train_sequence as training


def small_network(seed=0):
    torch.manual_seed(seed)
    return model.SequenceModel(width=24, conv_layers=2, kernel=5, recurrent_layers=2).eval()


def made_up_frames(clips=3, length=40):
    generator = np.random.default_rng(0)
    total = clips * length
    shape = data.normalize_hands(generator.normal(size=(total, 21, 3)))
    shape[5:8] = np.nan
    rows = [
        {"clip": f"{n}.mp4", "phrase": "ab", "signer": "s", "signing_ms": [1000, 2000], "start": n * length, "frames": length}
        for n in range(clips)
    ]
    times = np.tile(np.arange(length) * model.FRAME_MS, clips).astype(np.float32)
    still_shapes = data.normalize_hands(generator.normal(size=(12, 21, 3)))
    stills = {"shape": still_shapes, "labels": np.array(list("ABCD") * 3), "train": np.ones(12, dtype=bool)}
    return data.Frames({"train": {"clips": rows, "shape": shape, "position": generator.normal(size=(total, 3)).astype(np.float32), "time_ms": times}}, stills, "train")


def test_shape_features_match_the_letter_classifier():
    points = data.normalize_hands(np.random.default_rng(1).normal(size=(20, 21, 3)))
    expected = asl.model_features(points.reshape(-1, 63))[:, 3:]
    np.testing.assert_allclose(model.shape_features(torch.from_numpy(points)).numpy(), expected, atol=1e-5)


def test_normalization_matches_the_letter_classifier():
    world = np.random.default_rng(2).normal(size=(4, 21, 3))
    expected = [asl.normalize_landmarks(hand) for hand in world]
    np.testing.assert_allclose(data.normalize_hands(world).reshape(4, 63), expected, atol=1e-6)


def test_future_frames_never_change_earlier_output():
    network = small_network()
    inputs = torch.randn(1, 30, model.INPUTS)
    changed = inputs.clone()
    changed[:, 18:] = torch.randn(1, 12, model.INPUTS)
    with torch.no_grad():
        first, second = network(inputs), network(changed)
    torch.testing.assert_close(first[:, :18], second[:, :18])
    assert not torch.allclose(first[:, 18:], second[:, 18:])


def test_movement_is_measured_in_palm_lengths_per_frame_and_survives_short_gaps():
    size = math.log(0.25)
    position = torch.tensor([[[0.0, 0, size], [float("nan")] * 3, [0.5, 0, size], [0.5, 0.25, size], [0.9, 0.9, size]]])
    seen = torch.tensor([[True, False, True, True, True]])
    times = torch.tensor([[0.0, 1, 2, 3, 30]]) * model.FRAME_MS
    moved = model.movement(position, seen, times)[0]
    torch.testing.assert_close(moved[2], torch.tensor([1.0, 0, 0]))
    torch.testing.assert_close(moved[3], torch.tensor([0, 1.0, 0]))
    assert moved[[0, 1, 4]].abs().sum() == 0


def test_page_shapes_follow_the_one_hand_rule():
    world = np.arange(4 * 63, dtype=np.float32).reshape(4, 21, 3)
    arrays = {"world": world, "hands": np.array([1, 2, 1, 1]), "other_frame": np.array([2]), "other_world": -world[:1]}
    shapes, other = data.page_shapes(arrays, 0, 4)
    assert np.isnan(shapes[1]).all()
    np.testing.assert_array_equal(shapes[2], -world[0])
    assert other.tolist() == [False, False, True, False]


def test_exported_model_reads_back_within_rounding_and_runs_the_same_twice():
    network = small_network()
    content = export.pack(network, {"run": "test"})
    restored, header = export.unpack(content)
    assert header["characters"] == model.CHARACTERS
    for name, tensor in network.state_dict().items():
        limit = tensor.abs().max() / 127 if tensor.ndim > 1 else 1e-9
        assert (tensor - restored.state_dict()[name]).abs().max() <= limit
    assert export.pack(restored, {"run": "test"}) == content


def test_greedy_text_collapses_repeats_and_keeps_doubles_after_a_blank():
    a, b = model.INDEX["a"], model.INDEX["2"]
    best = [0, a, a, 0, a, b, b, 0]
    scores = np.full((8, model.CLASSES), -9.0)
    scores[np.arange(8), best] = 0
    scores[5:7, model.INDEX["v"]] = -1
    scores[5:7, 0] = -2
    assert scoring.greedy_events(scores) == [(1, "a"), (4, "a"), (5, "2")]
    assert scoring.greedy_text(scores, "abcv") == "aav"


def test_error_rate_counts_missed_wrong_and_extra():
    result = scoring.scores(["abcd", "ef"], ["axd", "efg"])
    assert (result["wrong"] + result["missed"], result["extra"]) == (2, 1)
    assert result["character_error_rate"] == pytest.approx(3 / 6)
    letters = scoring.per_character(["aab"], ["ab"])
    assert letters["a"]["recall"] == 0.5 and letters["a"]["mistakes"] == {"missed": 1}


def test_voting_writes_a_held_letter_once_and_again_after_a_pause():
    times = np.arange(60) * 66.0
    best = np.zeros(60, dtype=int)
    best[25:45] = -1
    events = evaluate.voted_events(best, np.full(60, 0.9), times, evaluate.PAGE_RULE, 0.55)
    assert [letter for _, letter in events] == ["a", "a"]
    assert times[events[0][0]] >= evaluate.PAGE_RULE["window"] / 2
    assert evaluate.voted_events(best, np.full(60, 0.4), times, evaluate.PAGE_RULE, 0.55) == []


def test_made_up_spelling_marks_when_each_letter_is_reached():
    frames = made_up_frames()
    sample = data.spell(frames, "abba", np.random.default_rng(0), (500, 900), {})
    assert [letter for letter, _, _ in sample.marks] == list("abba")
    assert (np.diff(sample.time_ms) > 0).all()
    for letter, begin, end in sample.marks:
        held = sample.first[(sample.time_ms >= begin) & (sample.time_ms < end)]
        assert len(held) and set(held) <= set(frames.stills[letter])
    assert (sample.first[-data.TAIL_FRAMES:] == -1).all()


def test_slowing_down_keeps_the_hands_and_stretches_the_time():
    frames = made_up_frames()
    sample = data.whole_clip(frames, frames.clips["train"][0])
    slow = data.change_speed(sample, 2.0, np.random.default_rng(0), model.FRAME_MS, 0.0)
    assert slow.time_ms[-1] == pytest.approx(2 * sample.time_ms[-1], abs=model.FRAME_MS)
    assert set(slow.first) <= set(sample.first)
    assert ((slow.first >= 0) == (slow.second >= 0)).all()


def test_validation_choices_leave_out_phrases_of_the_test_set():
    frames = made_up_frames()
    frames.clips["validation"] = [{"phrase": "one"}, {"phrase": "two"}]
    assert training.choose_validation(frames, [{"phrase": "two"}]) == [{"phrase": "one"}]


def test_training_batch_gives_finite_inputs_and_loss():
    frames = made_up_frames()
    for row in frames.clips["train"]:
        row.update(frames_with_hand=37, signing_frames=15)
    frames.clips["signn"] = []
    sampler = training.Sampler(frames, {**training.CONFIG, "signn": False})
    batch = next(sampler.epoch(0))
    inputs = training.Inputs(frames, "cpu")(batch, mirror_share=0.5)
    assert torch.isfinite(inputs).all()
    output = small_network()(inputs)
    labels = [data.targets(text) for text in batch["texts"]]
    loss = torch.nn.functional.ctc_loss(
        output.transpose(0, 1), torch.tensor(sum(labels, [])), torch.tensor(batch["lengths"]), torch.tensor([len(row) for row in labels]))
    assert torch.isfinite(loss)


@pytest.mark.skipif(not export.BROWSER_MODEL.exists(), reason="no exported model")
def test_committed_parity_fixture_matches_the_committed_model():
    network, _ = export.load_exported()
    saved = json.loads(export.FIXTURE.read_text())
    current = export.parity_fixture(network)
    assert current["frames"] == saved["frames"]
    np.testing.assert_allclose(current["inputs"], saved["inputs"], atol=1e-4)
    np.testing.assert_allclose(np.exp(current["logProbabilities"]), np.exp(saved["logProbabilities"]), atol=1e-4)


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")
def test_voting_port_matches_the_page():
    """Run updateVotes from frontend/script.js itself on random frames and compare every shown letter."""
    generator = np.random.default_rng(4)
    times = np.cumsum(generator.uniform(66, 120, 1500))
    best = np.repeat(generator.integers(0, 24, 150), 10)
    noisy = generator.random(1500) < 0.25
    best[noisy] = generator.integers(-1, 24, noisy.sum())
    confidence = generator.uniform(0.3, 1, 1500)
    source = (asl.ROOT.parent / "frontend/script.js").read_text()
    constants = "\n".join(re.findall(r"^const (?:VOTE_WINDOW_MS|HOLD_MS|MIN_SHARE|MIN_FRAMES) = .*;$", source, re.M))
    function = source[source.index("function updateVotes("):source.index("function displayRecognitionResult(")]
    frames = [
        [evaluate.LETTERS_24[letter] if letter >= 0 and score >= 0.55 else "", float(score), float(now)]
        for letter, score, now in zip(best, confidence, times)
    ]
    script = f"""{constants}
let recentVotes = [], lastSeenAt = 0, currentLetter = "";
{function}
const events = [];
{json.dumps(frames)}.forEach(([letter, confidence, now], frame) => {{
  const before = currentLetter;
  updateVotes(letter, letter ? confidence : 0, now);
  if (currentLetter && currentLetter !== before) events.push([frame, currentLetter]);
}});
console.log(JSON.stringify(events));"""
    result = subprocess.run(["node", "-"], input=script, capture_output=True, text=True, check=True)
    expected = [tuple(event) for event in json.loads(result.stdout)]
    assert len(expected) > 50
    assert evaluate.voted_events(best, confidence, times, evaluate.PAGE_RULE, 0.55) == expected


def test_delay_starts_when_the_hand_appears_and_skips_repeated_letters():
    frames = made_up_frames()
    sample = data.spell(frames, "ab", np.random.default_rng(0), (500, 900), {})
    assert sample.marks[0][1] == 0 and sample.first[0] >= 0
    times = np.arange(10) * 100.0
    empty = np.zeros(10, dtype=int)
    spelled = lambda text, marks: data.Sample(empty, empty, empty, times, text, None, marks)
    marks = [("a", 0.0, 400.0), ("b", 500.0, 900.0)]
    assert evaluate.delays([spelled("ab", marks)], [[(2, "a"), (7, "b")]])["median_ms"] == 200
    assert evaluate.delays([spelled("aa", marks)], [[(2, "a")]])["letters"] == 0
