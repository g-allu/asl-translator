"""Write the page's sample replays: hand points of a few validation clips.

ASL_DATA=... python -m ml.export_samples

Only hand points and their times are written. There is no video, face, signer id, or clip
name. The clips come from FSboard (CC BY 4.0), which the page and frontend/samples/README.md credit.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

if __package__:
    from . import asl_model as asl
    from . import fingerspelling_data as spelling
    from . import sequence_data as data
else:
    import asl_model as asl
    import fingerspelling_data as spelling
    import sequence_data as data

OUTPUT = asl.ROOT.parent / "frontend/samples/samples.json"
# Phrase and number of frames. Place names, so that no sample spells a person's name. The third one is read with a mistake on purpose.
CHOICES = (("omaha nebraska", 91), ("hampton virginia", 57), ("college station texas", 151))


def sample(row: dict, arrays: dict) -> dict:
    """World points in 0.01 mm and image points in 1/10000 of the frame, as whole numbers."""
    world, other = data.page_shapes(arrays, row["start"], row["start"] + row["frames"])
    if other.any():
        raise ValueError("Frames with only the other hand have no stored image position")
    image = arrays["image"][row["start"]:row["start"] + row["frames"], :, :2]
    times = arrays["time_ms"][row["start"]:row["start"] + row["frames"]]
    whole = lambda values, scale: np.rint(np.asarray(values, dtype=float) * scale).astype(int).ravel().tolist()
    return {
        "signed": row["phrase"], "aspect": round(row["width"] / row["height"], 6),
        "frames": [
            [round(float(now)), *([whole(hand, 1e5), whole(place, 1e4)] if np.isfinite(hand).all() else [])]
            for now, hand, place in zip(times, world, image)
        ],
    }


def main() -> None:
    clips, arrays = spelling.load_set(data.PROCESSED / "validation")
    chosen = [next(row for row in clips if (row["phrase"], row["frames"]) == choice) for choice in CHOICES]
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps([sample(row, arrays) for row in chosen], separators=(",", ":")) + "\n")
    print(f"Saved {OUTPUT} ({OUTPUT.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
