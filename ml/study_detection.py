"""Find out why hands are missed and compare ways to recover them.

Uses only training and validation images, so the test split stays unseen.
"""

from __future__ import annotations

import argparse
from collections import Counter
import io
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageOps
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

if __package__:
    from . import asl_model as asl
else:
    import asl_model as asl

REPORT = asl.REPORTS / "detection_study.json"
# The detector and threshold in use before this study.
PREVIOUS_PASSES = ("plain", "padded")
PREVIOUS_THRESHOLD = 0.55
# A line drawing has no color, so its color channels are almost equal.
DRAWING_MAX_CHROMA = 20
WORKERS = 4


def brighten(image: Image.Image) -> Image.Image:
    return image.point([round(255 * (level / 255) ** 0.6) for level in range(256)] * 3)


COLORS = {
    "unchanged": lambda image: image,
    "skin tint": asl.tint_like_skin,
    "gray": lambda image: image.convert("L").convert("RGB"),
    "brighter": brighten,
    "contrast": lambda image: ImageOps.autocontrast(image, cutoff=1),
    "equalized": ImageOps.equalize,
    "blurred": lambda image: image.filter(ImageFilter.GaussianBlur(1.5)),
    "mirrored": ImageOps.mirror,
}
# Each candidate is a third attempt after the plain and padded ones: color, border, detection confidence.
CANDIDATES = [
    *(("skin tint", border, 0.5) for border in (0, 0.25, 0.5, 1)),
    *(("unchanged", border, 0.5) for border in (0.25, 1, 1.5)),
    *(("unchanged", 0.5, confidence) for confidence in (0.3, 0.2)),
    *((color, 0.5, 0.5) for color in COLORS if color not in ("unchanged", "skin tint")),
]


def is_drawing(image: Image.Image) -> bool:
    pixels = np.asarray(image.convert("RGB"), dtype=np.int16)
    return bool(np.percentile(pixels.max(axis=2) - pixels.min(axis=2), 99) < DRAWING_MAX_CHROMA)


def add_border(image: Image.Image, border: float) -> Image.Image:
    return ImageOps.expand(image, border=max(1, round(max(image.size) * border)), fill=(0, 0, 0)) if border else image


def without_hands(extractor: asl.HandExtractor, image: Image.Image) -> Image.Image | None:
    """Paint over the hands MediaPipe finds, to test whether a retry invents one."""
    import cv2

    pixels = np.ascontiguousarray(image)
    found = extractor.detector.detect(extractor.mp.Image(image_format=extractor.mp.ImageFormat.SRGB, data=pixels))
    if not found.hand_landmarks:
        return None
    mask = np.zeros(pixels.shape[:2], np.uint8)
    for hand in found.hand_landmarks:
        points = np.asarray([[point.x * image.width, point.y * image.height] for point in hand])
        center = points.mean(axis=0)
        cv2.fillConvexPoly(mask, cv2.convexHull((center + (points - center) * 1.6).astype(np.int32)), 255)
    return Image.fromarray(cv2.inpaint(pixels, mask, 5, cv2.INPAINT_TELEA))


def decoded(rows: set[int]):
    for row, letter, content in asl.source_rows():
        if row in rows:
            with Image.open(io.BytesIO(content)) as image:
                yield row, letter, image.convert("RGB")


def try_candidate(job):
    (color, border, confidence), missed, sampled = job

    def attempt(extractor, image, options):
        return extractor._detect(add_border(COLORS[options[0]](image), options[1]))

    with asl.HandExtractor() as previous, asl.HandExtractor(detection_confidence=confidence) as extractor:
        recovered = [(letter, *attempt(extractor, image, (color, border))) for _, letter, image in decoded(missed)]
        blanks, before, after = 0, 0, 0
        for _, _, image in decoded(sampled):
            blank = without_hands(previous, image)
            if blank is None:
                continue
            blanks += 1
            earlier = any(attempt(previous, blank, ("unchanged", pad))[1] != "no_hand" for pad in (0, asl.RETRY_PADDING))
            before += earlier
            after += earlier or attempt(extractor, blank, (color, border))[1] != "no_hand"
    return (color, border, confidence), recovered, (blanks, before, after)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=REPORT)
    arguments = parser.parse_args()
    data, splits = asl.load_features(), json.loads(asl.SPLITS.read_text())["splits"]
    rows, labels = data["rows"], data["labels"]
    train, validation = np.isin(rows, splits["train"]), np.isin(rows, splits["validation"])
    missed = ~np.isin(data["passes"], PREVIOUS_PASSES)
    seen = set(rows[train | validation].tolist())
    drawings = {row for row, _, image in decoded(seen) if is_drawing(image)}
    drawing = np.isin(rows, list(drawings))

    # The previous classifier never saw the hands that the previous detector missed.
    chosen = train & ~missed & np.isfinite(data["features"]).all(axis=1)
    features = data["features"][chosen]
    model = make_pipeline(StandardScaler(), SVC(C=10, gamma="scale", probability=True, random_state=asl.SEED))
    model.fit(
        asl.model_features(np.vstack([features, asl.mirror_landmarks(features)])),
        np.concatenate([labels[chosen], labels[chosen]]),
    )

    missed_photos = set(rows[(train | validation) & missed & ~drawing].tolist())
    sampled = set(rows[validation & ~drawing & (rows % 4 == 1)].tolist())
    with Pool(WORKERS) as pool:
        trials = pool.map(try_candidate, [(candidate, missed_photos, sampled) for candidate in CANDIDATES], chunksize=1)

    results = []
    for (color, border, confidence), recovered, (blanks, before, after) in trials:
        truth = np.asarray([letter for letter, _, _ in recovered])
        found = np.asarray([np.full(63, np.nan) if feature is None else feature for _, feature, _ in recovered], dtype=np.float32)
        predicted, _ = asl.model_predictions(model, found, PREVIOUS_THRESHOLD)
        results.append({
            "color": color, "border": border, "detection_confidence": confidence,
            "hands_found": int(np.isfinite(found).all(axis=1).sum()),
            "right_letters": int((predicted == truth).sum()),
            "wrong_letters": int(((predicted != truth) & (predicted != "REJECT")).sum()),
            "frames_without_a_hand": blanks, "false_hands_before": before, "false_hands_with_retry": after,
        })
    results.sort(key=lambda result: result["wrong_letters"] - result["right_letters"])
    report = {
        "note": "Training and validation images only. Retries run on photos that the previous detector missed.",
        "missed_by_previous_detector": {
            name: {
                kind: {"images": int((split & group).sum()), "missed": int((split & group & missed).sum())}
                for kind, group in (("drawings", drawing), ("photos", ~drawing))
            }
            for name, split in (("train", train), ("validation", validation))
        },
        "missed_photos_by_letter": dict(sorted(Counter(labels[np.isin(rows, list(missed_photos))].tolist()).items())),
        "missed_photos": len(missed_photos), "retries": results,
    }
    asl.write_json(arguments.report, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
