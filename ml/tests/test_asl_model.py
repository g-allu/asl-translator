"""Regression tests for the static-alphabet ASL model."""

import numpy as np
import pytest

from ml import asl_model as asl


def hand(seed=0):
    rng = np.random.default_rng(seed)
    points = rng.normal(size=(21, 3))
    points[9] = points[0] + np.array([0.0, 1.0, 0.0])
    return asl.normalize_landmarks(points)


def test_letters_cover_static_alphabet_without_motion_letters():
    assert len(asl.LETTERS) == 24
    assert "J" not in asl.LETTERS and "Z" not in asl.LETTERS
    assert asl.LETTERS[0] == "A" and asl.LETTERS[-1] == "Y"
    assert asl.CLASSES == asl.LETTERS


def test_target_labels_keep_every_static_letter():
    assert asl.target_labels(np.array(["A", "M", "Y", "J"])).tolist() == ["A", "M", "Y", "OTHER"]


def test_model_features_append_geometry_and_keep_landmarks():
    features = np.stack([hand(0), hand(1)])
    expanded = asl.model_features(features)
    assert expanded.shape == (2, 63 + 37 + 1 + 5 + 3 + 15 + 3)
    np.testing.assert_allclose(expanded[:, :63], features, rtol=1e-6)
    assert np.isfinite(expanded).all()


def test_model_features_transform_predictably_under_mirroring():
    features = hand(2)[None, :]
    original, mirrored = asl.model_features(features)[0], asl.model_features(asl.mirror_landmarks(features))[0]
    np.testing.assert_allclose(mirrored[:63:3], -features[0, ::3])
    # Distances, angles, finger crossing, and thumb placement do not depend on handedness.
    for block in (slice(63, 101), slice(106, 109)):
        np.testing.assert_allclose(original[block], mirrored[block], rtol=1e-5, atol=1e-6)
    # Reflection flips the palm normal's y/z, so tip heights above the palm change sign.
    np.testing.assert_allclose(original[101:106], -mirrored[101:106], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(original[109:124:3], -mirrored[109:124:3], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(original[124:], mirrored[124:] * [1, -1, -1], rtol=1e-5, atol=1e-6)


class ScriptedExtractor(asl.HandExtractor):
    """Return the given statuses in order and remember the images that were tried."""

    def __init__(self, *statuses):
        self.statuses, self.images = list(statuses), []

    def _detect(self, image):
        self.images.append(image)
        status = self.statuses[len(self.images) - 1]
        return (hand() if status == "ok" else None), status


def test_extractor_retries_close_up_hands_with_padding():
    from PIL import Image

    extractor = ScriptedExtractor("no_hand", "ok")
    feature, status, used = extractor.extract_detailed(Image.new("RGB", (100, 80)))
    assert (status, used) == ("ok", "padded") and feature is not None
    assert [image.size for image in extractor.images] == [(100, 80), (200, 180)]


def test_extractor_tries_skin_tones_last():
    from PIL import Image

    extractor = ScriptedExtractor("no_hand", "no_hand", "ok")
    _, status, used = extractor.extract_detailed(Image.new("RGB", (100, 80), (255, 255, 255)))
    assert (status, used) == ("ok", "tinted")
    last = extractor.images[-1]
    assert last.size == (200, 180)
    assert last.getpixel((0, 0)) == (0, 0, 0)
    assert last.getpixel((100, 90)) == asl.TINT_LIGHT


def test_extractor_reports_no_hand_after_every_retry():
    from PIL import Image

    extractor = ScriptedExtractor("no_hand", "no_hand", "no_hand")
    assert extractor.extract(Image.new("RGB", (64, 64))) == (None, "no_hand")
    assert len(extractor.images) == 3


def test_tint_keeps_brightness_order():
    from PIL import Image

    pixels = [(0, 0, 0), (255, 0, 0), (0, 255, 0), (255, 255, 255)]
    image = Image.new("RGB", (4, 1))
    image.putdata(pixels)
    tinted = np.asarray(asl.tint_like_skin(image))[0].tolist()
    # Red has luma 76 and green 150 of 255. The JavaScript test expects the same values.
    assert tinted == [[60, 30, 20], [118, 88, 75], [174, 144, 128], [255, 225, 205]]


def test_extractor_does_not_retry_multiple_hands():
    class Fake(asl.HandExtractor):
        def __init__(self):
            self.calls = 0

        def _detect(self, image):
            self.calls += 1
            return None, "multiple_hands"

    from PIL import Image

    extractor = Fake()
    assert extractor.extract(Image.new("RGB", (64, 64))) == (None, "multiple_hands")
    assert extractor.calls == 1


def test_mirror_does_not_modify_input():
    features = hand(3)[None, :]
    copy = features.copy()
    asl.mirror_landmarks(features)
    np.testing.assert_array_equal(features, copy)


def test_metrics_without_unsupported_samples_skip_rejection():
    truth = np.array(list(asl.LETTERS))
    metrics = asl.metrics_for(truth, truth.copy())
    assert metrics["unsupported_rejection_rate"] is None
    assert metrics["accepted_letter_precision"] == 1.0
    assert metrics["acceptance_passed"]


def test_metrics_fail_when_a_letter_has_low_recall():
    truth = np.array(list(asl.LETTERS) * 5)
    predicted = np.where(truth == "M", "REJECT", truth)
    assert not asl.metrics_for(truth, predicted)["acceptance_passed"]


class FixedModel:
    classes_ = np.array(["A", "B"])

    def __init__(self, probabilities):
        self.probabilities = np.asarray(probabilities)

    def predict_proba(self, features):
        assert features.shape[1] > 63
        return self.probabilities[: len(features)]


def test_predictions_reject_low_confidence_and_missing_hands():
    features = np.stack([hand(4), hand(5), np.full(63, np.nan, dtype=np.float32)])
    model = FixedModel([[0.9, 0.1], [0.45, 0.55]])
    predicted, scores = asl.model_predictions(model, features, 0.6)
    assert predicted.tolist() == ["A", "REJECT", "REJECT"]
    np.testing.assert_allclose(scores, [0.9, 0.55, 0.0])


@pytest.fixture(scope="module")
def bundle():
    if not asl.MODEL.exists() or not asl.LANDMARKER.exists():
        pytest.skip("Trained model assets are missing")
    return asl.load_model()


def test_saved_model_matches_alphabet_contract(bundle):
    metadata = bundle["metadata"]
    assert tuple(bundle["model"].classes_) == asl.LETTERS
    assert metadata["model_feature_version"] == asl.MODEL_FEATURE_VERSION
    assert metadata["unsupported_letters"] == ["J", "Z"]
    assert asl.MIN_THRESHOLD <= metadata["threshold"] <= 0.95
    assert bundle["model"].n_features_in_ == asl.model_features(hand()[None, :]).shape[1]


def test_saved_model_separates_held_out_letters(bundle):
    if not asl.FEATURES.exists() or not asl.SPLITS.exists():
        pytest.skip("Feature cache and splits are missing")
    import json

    data = asl.load_features()
    test_rows = json.loads(asl.SPLITS.read_text())["splits"]["test"]
    indices = np.flatnonzero(np.isin(data["rows"], test_rows))
    indices = indices[np.isfinite(data["features"][indices]).all(axis=1)]
    predicted, _ = asl.model_predictions(bundle["model"], data["features"][indices], bundle["metadata"]["threshold"])
    metrics = asl.metrics_for(asl.target_labels(data["labels"][indices]), predicted)
    assert metrics["accepted_letter_precision"] >= 0.97
    assert metrics["supported_recall"] >= 0.92
    assert set(predicted) - {"REJECT"} == set(asl.LETTERS)


def test_predict_image_without_hand_reports_no_hand(bundle):
    from PIL import Image

    with asl.HandExtractor() as extractor:
        result = asl.predict_image(Image.new("RGB", (320, 240)), extractor, bundle)
    assert result == {"status": "no_hand", "letter": None, "confidence": None}


FRAME = 0.05  # 20 frames per second


def recognized(letter, confidence=0.8):
    return {"status": "recognized", "letter": letter, "confidence": confidence}


UNCERTAIN = {"status": "uncertain", "letter": None, "confidence": 0.4}
NO_HAND = {"status": "no_hand", "letter": None, "confidence": None}


def feed(stable, results, start=0.0):
    shown = []
    for index, result in enumerate(results):
        shown.append(stable.update(result, now=start + index * FRAME))
    return shown


def test_stable_prediction_waits_for_the_window_to_agree():
    shown = feed(asl.StablePrediction(window=0.6), [recognized("B")] * 8)
    # Nothing shows until the window is half full (0.3 s), then B locks in.
    assert shown[:6] == [None] * 6
    assert shown[-1] == "B"


def test_stable_prediction_ignores_single_bad_frames():
    stable = asl.StablePrediction()
    feed(stable, [recognized("B")] * 12)
    shown = feed(stable, [recognized("R"), UNCERTAIN, NO_HAND, recognized("B"), recognized("B")], start=12 * FRAME)
    assert shown == ["B"] * 5


def test_stable_prediction_holds_through_short_dropouts_and_clears_after_long_ones():
    stable = asl.StablePrediction(hold=0.4)
    feed(stable, [recognized("B")] * 12)
    short = feed(stable, [NO_HAND] * 6, start=12 * FRAME)  # 0.3 s
    assert short == ["B"] * 6
    long = feed(stable, [NO_HAND] * 4, start=18 * FRAME)  # past 0.4 s without B
    assert long[-1] is None


def test_stable_prediction_switches_only_when_new_letter_wins_window():
    stable = asl.StablePrediction()
    feed(stable, [recognized("B")] * 12)
    shown = feed(stable, [recognized("C")] * 12, start=12 * FRAME)
    assert shown[0] == "B"
    assert shown[-1] == "C"
    switch = shown.index("C")
    assert switch >= 3


def test_stable_prediction_shows_nothing_without_a_majority():
    stable = asl.StablePrediction()
    shown = feed(stable, [recognized("M"), recognized("N")] * 10)
    assert set(shown) == {None}
    assert stable.leader in {"M", "N"} and stable.leader_share < 0.6


def test_stable_prediction_rejects_non_positive_settings():
    with pytest.raises(ValueError):
        asl.StablePrediction(window=0)
    with pytest.raises(ValueError):
        asl.StablePrediction(hold=-1)


def test_webcam_cli_accepts_window_and_hold(monkeypatch):
    calls = []
    monkeypatch.setattr(asl, "webcam", lambda *args: calls.append(args))
    asl.main(["webcam", "--camera", "1", "--window", "1.0", "--hold", "0.6"])
    asl.main(["--camera", "0"])
    assert calls == [(1, 1.0, 0.6), (0, 0.6, 0.4)]


@pytest.mark.parametrize("value", ["0", "-0.5", "abc", "nan"])
def test_webcam_cli_rejects_bad_window(value, capsys):
    with pytest.raises(SystemExit):
        asl.main(["webcam", "--window", value])
