"""Export the trained sequence model for the browser with 8-bit weights.

python -m ml.export_sequence_model ml/data/sequence/runs/NAME/model.pt --fixture
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import struct

import numpy as np
import torch

if __package__:
    from . import asl_model as asl
    from . import sequence_model as model
else:
    import asl_model as asl
    import sequence_model as model

FRONTEND = asl.ROOT.parent / "frontend"
BROWSER_MODEL = FRONTEND / "models/asl-sequence.bin"
FIXTURE = FRONTEND / "tests/fixtures/sequence-parity.json"
MAGIC = b"ASLS"
FORMAT_VERSION = 1


def pack(network: model.SequenceModel, details: dict) -> bytes:
    """Magic, header length, JSON header, then float32 data followed by int8 data.

    Each row of a weight matrix is stored as int8 with its own float32 scale. Biases,
    norms, and input scaling stay float32. Python is scored on these rounded weights too.
    """
    floats, small, tensors = [], [], {}
    float_at = small_at = 0
    for name, tensor in network.state_dict().items():
        values = tensor.detach().cpu().numpy().astype(np.float32)
        entry = {"shape": list(values.shape)}
        if values.ndim > 1:
            rows = values.reshape(len(values), -1)
            scale = np.maximum(np.abs(rows).max(axis=1), 1e-12) / 127
            entry.update(type="int8", offset=small_at, scale=float_at)
            whole = np.clip(np.rint(rows / scale[:, None]), -127, 127).astype(np.int8)
            small.append(whole.tobytes())
            small_at += whole.size
            values = scale.astype(np.float32)
        else:
            entry.update(type="float32", offset=float_at)
        floats.append(values.astype("<f4").tobytes())
        float_at += values.size
        tensors[name] = entry
    header = {
        "format": FORMAT_VERSION, "featureVersion": model.FEATURE_VERSION, "characters": model.CHARACTERS,
        "width": network.config["width"], "convLayers": network.config["conv_layers"], "kernel": network.config["kernel"],
        "recurrentLayers": network.config["recurrent_layers"], "floats": float_at, "tensors": tensors, **details,
    }
    text = json.dumps(header, separators=(",", ":"), allow_nan=False).encode()
    text += b" " * (-len(text) % 4)
    return b"".join([MAGIC, struct.pack("<I", len(text)), text, *floats, *small])


def unpack(content: bytes) -> tuple[model.SequenceModel, dict]:
    """The model exactly as the browser runs it."""
    if content[:4] != MAGIC:
        raise ValueError("Not an exported sequence model")
    length = struct.unpack_from("<I", content, 4)[0]
    header = json.loads(content[8:8 + length])
    if header["format"] != FORMAT_VERSION or header["featureVersion"] != model.FEATURE_VERSION:
        raise ValueError("The sequence model was exported for a different feature version")
    at = 8 + length
    floats = np.frombuffer(content, "<f4", header["floats"], at)
    small = np.frombuffer(content, np.int8, offset=at + 4 * header["floats"])
    state = {}
    for name, entry in header["tensors"].items():
        size, shape = int(np.prod(entry["shape"])), entry["shape"]
        if entry["type"] == "int8":
            rows = small[entry["offset"]:entry["offset"] + size].reshape(shape[0], -1).astype(np.float32)
            values = (rows * floats[entry["scale"]:entry["scale"] + shape[0], None]).reshape(shape)
        else:
            values = floats[entry["offset"]:entry["offset"] + size].reshape(shape)
        state[name] = torch.from_numpy(np.array(values))
    network = model.SequenceModel(header["width"], header["convLayers"], header["kernel"], header["recurrentLayers"], 0.0)
    network.load_state_dict(state)
    return network.eval(), header


def load_exported(path: Path = BROWSER_MODEL) -> tuple[model.SequenceModel, dict]:
    return unpack(path.read_bytes())


def fixture_frames(seed: int = 3, count: int = 70) -> list[dict]:
    """A made-up moving hand with uneven timing and gaps. No person's data is included."""
    generator = np.random.default_rng(seed)
    fingers = np.array([[0, 0, 0]] + [[(finger - 2) * 0.02, -0.03 - 0.02 * joint, 0] for finger in range(5) for joint in range(1, 5)])
    poses = [fingers + generator.normal(0, 0.012, fingers.shape) for _ in range(6)]
    frames, now = [], 1000.0
    for index in range(count):
        now += float(generator.uniform(66, 110)) if index != 50 else 1500.0
        part = index / count * (len(poses) - 1)
        world = poses[int(part)] * (1 - part % 1) + poses[int(part) + 1] * (part % 1) + generator.normal(0, 0.0005, fingers.shape)
        center = np.array([0.5 + 0.1 * np.sin(index / 5), 0.5 + 0.05 * np.cos(index / 7)])
        image = center + world[:, :2] * np.array([1.5, 2.0])
        missing = index < 2 or index in (20, 21, 40) or 50 <= index < 53
        frames.append({
            "time": round(now, 3),
            "world": None if missing else np.round(world, 6).tolist(),
            "image": None if missing else np.round(image, 6).tolist(),
        })
    return frames


def run_frames(network: model.SequenceModel, frames: list[dict], aspect: float) -> tuple[np.ndarray, np.ndarray]:
    """Inputs and log probabilities for raw landmarks, as the browser receives them."""
    empty = np.full((21, 3), np.nan)
    shape = model.normalize_hands(np.stack([empty if frame["world"] is None else np.asarray(frame["world"]) for frame in frames]))
    image = np.stack([empty[:, :2] if frame["image"] is None else np.asarray(frame["image"]) for frame in frames])
    position = model.hand_positions(shape, image, aspect)
    time_ms = np.asarray([frame["time"] for frame in frames]) - frames[0]["time"]
    convert = lambda values: torch.from_numpy(np.asarray(values, dtype=np.float32))[None]
    inputs = model.frame_inputs(convert(shape), convert(position), torch.from_numpy(np.isfinite(shape[:, 0, 0]))[None], convert(time_ms))
    with torch.no_grad():
        return inputs[0].numpy(), network(inputs)[0].numpy()


def parity_fixture(network: model.SequenceModel) -> dict:
    frames, aspect = fixture_frames(), 4 / 3
    inputs, outputs = run_frames(network, frames, aspect)
    rounded = lambda values: [[float(f"{value:.7g}") for value in row] for row in values.tolist()]
    return {
        "note": "Random moving points, not a real hand.", "aspect": aspect, "frames": frames,
        "inputs": rounded(inputs), "logProbabilities": rounded(outputs),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, default=BROWSER_MODEL)
    parser.add_argument("--fixture", action="store_true", help="also rewrite the committed parity fixture")
    arguments = parser.parse_args()
    saved = torch.load(arguments.checkpoint, map_location="cpu")
    config = saved["config"]
    network = model.SequenceModel(**{key: config[key] for key in ("width", "conv_layers", "kernel", "recurrent_layers", "dropout")})
    network.load_state_dict(saved["network"])
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_bytes(pack(network, {"run": arguments.checkpoint.parent.name}))
    print(f"Saved {arguments.output} ({arguments.output.stat().st_size:,} bytes)")
    if arguments.fixture:
        FIXTURE.write_text(json.dumps(parity_fixture(load_exported(arguments.output)[0]), separators=(",", ":")) + "\n")
        print(f"Saved {FIXTURE}")


if __name__ == "__main__":
    main()
