"""Streaming model that turns hand landmarks into spelled text, one video frame at a time.

Every layer looks only at the past, so a browser can feed frames as they arrive and
gets the same output as a whole clip run at once. frontend/sequence-model.js is the
JavaScript port. Training is in train_sequence.py and needs requirements-train.txt.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

FEATURE_VERSION = "page-hand-shape-motion-gap-v1"
# CTC's blank is class 0. Symbols too rare to learn are left out of the targets.
CHARACTERS = "abcdefghijklmnopqrstuvwxyz0123456789 ./-:_+=?%"
BLANK = 0
CLASSES = len(CHARACTERS) + 1
INDEX = {character: number + 1 for number, character in enumerate(CHARACTERS)}

FRAME_MS = 1000 / 15
# Movement is unknown after the hand was away for this long.
LONGEST_GAP_MS = 1000
MOTION_LIMIT = 3.0
STEP_LIMIT = 4.0
PALM = (0, 5, 9, 13, 17)
SHAPE_FEATURES = 124  # 20 points without the wrist, plus 64 distances, angles, and directions
INPUTS = SHAPE_FEATURES + 3 + 2  # movement in x, y, and depth; hand seen; time step

FINGERTIPS = (4, 8, 12, 16, 20)
FINGER_CHAINS = ((1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20))
THUMB_TARGETS = (5, 6, 9, 10, 13, 14, 17)
DIRECTIONS = ((2, 4), (5, 8), (9, 12), (13, 16), (17, 20))
THUMB_GAPS = ((6, 10), (10, 14), (14, 18))


def normalize_hands(world: np.ndarray) -> np.ndarray:
    """Same as asl_model.normalize_landmarks, for many hands. Missing hands stay NaN."""
    relative = world - world[:, :1]
    size = np.linalg.norm(relative[:, 9], axis=1)
    return relative / np.where(size < 1e-8, np.nan, size)[:, None, None]


def hand_positions(shape: np.ndarray, image: np.ndarray, aspect: float | np.ndarray) -> np.ndarray:
    """Palm center in image heights and the log of the palm length, from image landmarks.

    The palm length comes from fitting the normalized world landmarks to the image, so it
    does not shrink when the palm points at the camera.
    """
    flat = image[:, :, :2] * np.stack([np.broadcast_to(aspect, len(image)), np.ones(len(image))], axis=1)[:, None]
    spread = lambda points: np.sqrt(((points - points.mean(axis=1, keepdims=True)) ** 2).sum(axis=(1, 2)))
    with np.errstate(invalid="ignore", divide="ignore"):
        size = np.log(np.maximum(spread(flat) / np.maximum(spread(shape[:, :, :2]), 1e-8), 1e-8))
    return np.concatenate([flat[:, list(PALM)].mean(axis=1), size[:, None]], axis=1)


def shape_features(points: torch.Tensor) -> torch.Tensor:
    """Torch version of asl_model.model_features without the wrist. points is (..., 21, 3)."""
    def dot(a, b):
        return (a * b).sum(-1)

    def size(a):
        return torch.sqrt(dot(a, a) + 1e-12)

    def unit(a):
        return a / size(a).clamp_min(1e-8).unsqueeze(-1)

    def pick(indices):
        return points[..., list(indices), :]

    tips = pick(FINGERTIPS)
    first, second = zip(*((i, j) for i in range(5) for j in range(i + 1, 5)))
    joints = [(before, middle, after) for chain in FINGER_CHAINS for before, middle, after in zip((0, *chain), chain, chain[1:])]
    before, middle, after = (pick(indices) for indices in zip(*joints))
    thumb = points[..., 4:5, :]
    bases, ends = zip(*DIRECTIONS)
    palm = unit(torch.linalg.cross(points[..., 5, :] - points[..., 0, :], points[..., 17, :] - points[..., 0, :]))
    crossing = dot(palm, torch.linalg.cross(points[..., 8, :] - points[..., 5, :], points[..., 12, :] - points[..., 9, :]))
    left, right = zip(*THUMB_GAPS)
    return torch.cat([
        points[..., 1:, :].flatten(-2),
        size(tips[..., list(first), :] - tips[..., list(second), :]),
        size(tips),
        dot(before - middle, after - middle) / (size(before - middle) * size(after - middle)).clamp_min(1e-8),
        size(thumb - pick(THUMB_TARGETS)),
        crossing.unsqueeze(-1),
        dot(tips, palm.unsqueeze(-2)),
        size(thumb - (pick(left) + pick(right)) / 2),
        unit(pick(ends) - pick(bases)).flatten(-2),
        palm,
    ], dim=-1)


def movement(position: torch.Tensor, seen: torch.Tensor, time_ms: torch.Tensor) -> torch.Tensor:
    """Palm movement since the last seen hand, in palm lengths per 1/15 second. All inputs are (batch, time)."""
    steps = torch.arange(seen.shape[1], device=seen.device).expand_as(seen)
    last = torch.cummax(torch.where(seen, steps, -1), dim=1).values
    last = torch.cat([torch.full_like(last[:, :1], -1), last[:, :-1]], dim=1)
    known = last.clamp_min(0)
    previous = position.gather(1, known.unsqueeze(-1).expand_as(position))
    elapsed = time_ms - time_ms.gather(1, known)
    usable = seen & (last >= 0) & (elapsed <= LONGEST_GAP_MS)
    change = position - previous
    size = torch.exp((position[..., 2:] + previous[..., 2:]) / 2)
    change = torch.cat([change[..., :2] / size, change[..., 2:]], dim=-1)
    change = (change / (elapsed.clamp_min(1) / FRAME_MS).unsqueeze(-1)).clamp(-MOTION_LIMIT, MOTION_LIMIT)
    # Frames whose position is unknown have NaN here.
    return torch.where(usable.unsqueeze(-1), torch.nan_to_num(change, 0.0), 0.0)


def frame_inputs(shape: torch.Tensor, position: torch.Tensor, seen: torch.Tensor, time_ms: torch.Tensor) -> torch.Tensor:
    """Network inputs before scaling. shape is (batch, time, 21, 3) and may hold anything where seen is False."""
    step = torch.diff(time_ms, dim=1, prepend=time_ms[:, :1] - FRAME_MS) / FRAME_MS
    visible = seen.unsqueeze(-1)
    features = torch.where(visible, shape_features(torch.where(visible.unsqueeze(-1), shape, 0.0)), 0.0)
    return torch.cat([
        features, movement(position, seen, time_ms), visible.to(features.dtype), step.clamp(0, STEP_LIMIT).unsqueeze(-1),
    ], dim=-1)


class CausalConv(nn.Module):
    """Mix each channel over the last few frames, then mix channels."""

    def __init__(self, width: int, kernel: int, dropout: float):
        super().__init__()
        self.kernel = kernel
        self.norm = nn.LayerNorm(width)
        self.depthwise = nn.Conv1d(width, width, kernel, groups=width)
        self.expand = nn.Linear(width, 2 * width)
        self.project = nn.Linear(2 * width, width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        y = nn.functional.pad(self.norm(x).transpose(1, 2), (self.kernel - 1, 0))
        y = self.depthwise(y).transpose(1, 2)
        return x + self.dropout(self.project(nn.functional.silu(self.expand(y))))


class Recurrent(nn.Module):
    def __init__(self, width: int, dropout: float):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.gru = nn.GRU(width, width, batch_first=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return x + self.dropout(self.gru(self.norm(x))[0])


class SequenceModel(nn.Module):
    def __init__(self, width: int = 320, conv_layers: int = 2, kernel: int = 7, recurrent_layers: int = 3, dropout: float = 0.2):
        super().__init__()
        self.config = {
            "width": width, "conv_layers": conv_layers, "kernel": kernel,
            "recurrent_layers": recurrent_layers, "dropout": dropout,
        }
        self.register_buffer("mean", torch.zeros(INPUTS))
        self.register_buffer("scale", torch.ones(INPUTS))
        self.embed = nn.Linear(INPUTS, width)
        self.blocks = nn.ModuleList(
            [CausalConv(width, kernel, dropout) for _ in range(conv_layers)]
            + [Recurrent(width, dropout) for _ in range(recurrent_layers)]
        )
        self.norm = nn.LayerNorm(width)
        self.output = nn.Linear(width, CLASSES)
        self.dropout = nn.Dropout(dropout)

    def forward(self, inputs):
        """(batch, time, INPUTS) from frame_inputs to (batch, time, CLASSES) log probabilities."""
        seen = inputs[..., SHAPE_FEATURES + 3:SHAPE_FEATURES + 4]
        scaled = (inputs - self.mean) / self.scale
        # Without a hand, only the last two inputs carry information.
        scaled = torch.cat([scaled[..., :SHAPE_FEATURES + 3] * seen, inputs[..., SHAPE_FEATURES + 3:]], dim=-1)
        x = self.dropout(nn.functional.silu(self.embed(scaled)))
        for block in self.blocks:
            x = block(x)
        return self.output(self.norm(x)).log_softmax(-1)
