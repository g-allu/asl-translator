"""Export the trained SVM for the browser, plus fixtures that check the JavaScript port."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import struct

import numpy as np

if __package__:
    from . import asl_model as asl
else:
    import asl_model as asl

FRONTEND = asl.ROOT.parent / "frontend"
BROWSER_MODEL = asl.ROOT / "browser/asl-alphabet.bin"
FIXTURE = FRONTEND / "tests/fixtures/classifier-parity.json"
MAGIC = b"ASLM"
FORMAT_VERSION = 1
ACCEPTED_PER_LETTER = 2


def browser_model_bytes(bundle: dict) -> bytes:
    """Pack the model as: magic, header length, JSON header, float32 landmarks and coefficients.

    The 127 classifier inputs are all computed from 21 normalized landmarks, so each
    support vector is stored as landmarks only. The browser rebuilds the rest with the
    same function it uses for live frames. The wrist is always the origin and is left out.
    Rounding landmarks to 16 bits would save 0.6 MB, but it moves the stopping point of the
    iterative probability solver and shifts some probabilities by more than 0.001.
    """
    scaler, svm = bundle["model"][0], bundle["model"][-1]
    metadata = bundle["metadata"]
    if svm.kernel != "rbf" or svm.break_ties:
        raise ValueError("The browser classifier supports only an RBF SVC without break_ties")
    inputs = scaler.inverse_transform(svm.support_vectors_)
    landmarks = inputs[:, 3:63]
    if np.abs(inputs[:, :3]).max() > 1e-6:
        raise ValueError("Support vectors must use the wrist as the origin")
    header = {
        "format": FORMAT_VERSION,
        "letters": svm.classes_.tolist(),
        "threshold": metadata["threshold"],
        "featureVersion": metadata["feature_version"],
        "modelFeatureVersion": metadata["model_feature_version"],
        "retryPadding": asl.RETRY_PADDING,
        "retryTint": [asl.TINT_DARK, asl.TINT_LIGHT],
        "gamma": float(svm._gamma),
        "supportCounts": svm.n_support_.tolist(),
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "intercept": svm.intercept_.tolist(),
        "probA": svm._probA.tolist(),
        "probB": svm._probB.tolist(),
    }
    text = json.dumps(header, separators=(",", ":"), allow_nan=False).encode()
    # Typed arrays in JavaScript need their data to start on a four-byte boundary.
    text += b" " * (-len(text) % 4)
    return b"".join([
        MAGIC, struct.pack("<I", len(text)), text,
        landmarks.astype("<f4").tobytes(),
        np.asarray(svm.dual_coef_).astype("<f4").tobytes(),
    ])


def parity_samples(bundle: dict, features: np.ndarray, labels: np.ndarray, rows: np.ndarray) -> list[dict]:
    """Record what Python predicts for normalized landmarks."""
    model, threshold = bundle["model"], bundle["metadata"]["threshold"]
    predictions, _ = asl.model_predictions(model, features, threshold)
    probabilities = model.predict_proba(asl.model_features(features))
    return [
        {
            "row": int(row), "label": str(label),
            "letter": None if prediction == "REJECT" else str(prediction),
            "landmarks": [float(f"{value:.9g}") for value in feature],
            "probabilities": [float(f"{value:.9g}") for value in probability],
        }
        for row, label, prediction, feature, probability in zip(rows, labels, predictions, features, probabilities)
    ]


def parity_fixture(bundle: dict, every_sample: bool = False) -> dict:
    """Use cached test-split landmarks. No images are included."""
    data = asl.load_features()
    test_rows = json.loads(asl.SPLITS.read_text())["splits"]["test"]
    usable = np.isin(data["rows"], test_rows) & np.isfinite(data["features"]).all(axis=1)
    samples = parity_samples(bundle, data["features"][usable], data["labels"][usable], data["rows"][usable])
    detected = len(samples)
    if not every_sample:
        # Every rejected or wrong sample is a hard case; add a few ordinary ones per letter.
        counts: dict[str, int] = {}
        chosen = []
        for sample in samples:
            correct = sample["letter"] == sample["label"]
            counts[sample["label"]] = counts.get(sample["label"], 0) + correct
            if not correct or counts[sample["label"]] <= ACCEPTED_PER_LETTER:
                chosen.append(sample)
        samples = chosen
    generator = np.random.default_rng(asl.SEED)
    raw = generator.normal(size=(3, 21, 3)) * 0.05
    return {
        "threshold": bundle["metadata"]["threshold"],
        "letters": bundle["model"].classes_.tolist(),
        "testSplitDetectedHands": detected,
        "normalization": [
            {"points": points.tolist(), "landmarks": asl.normalize_landmarks(points).astype(float).tolist()}
            for points in raw
        ],
        "features": [
            {"landmarks": sample["landmarks"], "values": values.astype(float).tolist()}
            for sample, values in zip(samples[:3], asl.model_features(np.asarray([s["landmarks"] for s in samples[:3]])))
        ],
        "samples": samples,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", action="store_true", help="also rewrite the small committed parity fixture (needs the dataset cache)")
    parser.add_argument("--full-fixture", type=Path, metavar="PATH", help="write every cached test-split sample to PATH")
    arguments = parser.parse_args()
    bundle = asl.load_model()
    BROWSER_MODEL.parent.mkdir(parents=True, exist_ok=True)
    BROWSER_MODEL.write_bytes(browser_model_bytes(bundle))
    print(f"Saved {BROWSER_MODEL} ({BROWSER_MODEL.stat().st_size:,} bytes)")
    outputs = [(FIXTURE, False)] if arguments.fixture else []
    if arguments.full_fixture:
        outputs.append((arguments.full_fixture, True))
    for path, every_sample in outputs:
        fixture = parity_fixture(bundle, every_sample)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(fixture, separators=(",", ":"), allow_nan=False) + "\n")
        print(f"Saved {path} ({len(fixture['samples'])} of {fixture['testSplitDetectedHands']} detected test samples)")


if __name__ == "__main__":
    main()
