"""The committed browser assets must come from the committed Python model."""

import json
import struct

import numpy as np

from ml import asl_model as asl
from ml import build_word_list as word_list
from ml import export_browser_model as export


def test_committed_browser_model_matches_python_model():
    assert export.BROWSER_MODEL.read_bytes() == export.browser_model_bytes(asl.load_model())


def test_browser_model_header_describes_the_model():
    content = export.BROWSER_MODEL.read_bytes()
    length = struct.unpack_from("<I", content, 4)[0]
    header = json.loads(content[8:8 + length])
    assert content[:4] == export.MAGIC
    assert (8 + length) % 4 == 0
    assert tuple(header["letters"]) == asl.LETTERS
    assert header["featureVersion"] == asl.FEATURE_VERSION
    assert header["modelFeatureVersion"] == asl.MODEL_FEATURE_VERSION


def test_committed_parity_fixture_matches_python_predictions():
    fixture = json.loads(export.FIXTURE.read_text())
    bundle = asl.load_model()
    features = np.asarray([sample["landmarks"] for sample in fixture["samples"]], dtype=np.float32)
    labels = np.asarray([sample["label"] for sample in fixture["samples"]])
    rows = np.asarray([sample["row"] for sample in fixture["samples"]])
    current = export.parity_samples(bundle, features, labels, rows)
    assert [sample["letter"] for sample in current] == [sample["letter"] for sample in fixture["samples"]]
    np.testing.assert_allclose(
        [sample["probabilities"] for sample in current],
        [sample["probabilities"] for sample in fixture["samples"]], atol=1e-5,
    )


def test_browser_uses_the_same_hand_landmarker():
    assert asl.sha256(export.FRONTEND / "vendor/mediapipe/hand_landmarker.task") == asl.sha256(asl.LANDMARKER)


def test_word_list_is_cleaned_and_sorted_by_frequency():
    frequencies = "the 90\nof 95\nI 80\na 70\nb 60\ndon't 50\nrude 40\nZoo 30\nzoo 20\n"
    assert word_list.choose(frequencies, "rude\nugly\n", 3) == ["of", "the", "a"]
    assert word_list.choose(frequencies, "rude\nugly\n", 9) == ["of", "the", "a", "zoo"]


def test_page_samples_have_no_signer_or_clip_name():
    for sample in json.loads((export.FRONTEND / "samples/samples.json").read_text()):
        assert set(sample) == {"signed", "aspect", "frames"}
