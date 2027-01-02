"""Train the streaming letter model with CTC on hand landmarks.

python -m ml.train_sequence --name small --epochs 4 --set width=192
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
import signal
import time

import numpy as np
import torch

if __package__:
    from . import sequence_data as data
    from . import sequence_model as model
    from .fingerspelling_data import ctc_length
    from .sequence_scores import error_rate, greedy_text
else:
    import sequence_data as data
    import sequence_model as model
    from fingerspelling_data import ctc_length
    from sequence_scores import error_rate, greedy_text

RUNS = data.DATA / "sequence/runs"
# Share of the time the GPU works. ASL_DUTY=0.4 rests 60% of the time and keeps a laptop cool.
DUTY = float(os.environ.get("ASL_DUTY", 1))
SAVE_EVERY_SECONDS = 180
CONFIG = {
    "seed": 7, "epochs": 30, "batch_frames": 12_000, "learning_rate": 1.5e-3, "weight_decay": 0.02, "average": 0.999,
    "width": 320, "conv_layers": 2, "kernel": 7, "recurrent_layers": 3, "dropout": 0.2,
    "made_up_share": 0.12, "idle_share": 0.03, "join_share": 0.15, "signn": True, "mirror_share": 0.3,
    "longest_sample": 420,
}


def choose_validation(frames: data.Frames, test_clips: list[dict]) -> list[dict]:
    """Settings are chosen without the validation phrases that other signers also spell in the test set."""
    shared = {row["phrase"] for row in test_clips}
    return [row for row in frames.clips["validation"] if row["phrase"] not in shared]


def wait_for_gpu() -> None:
    """Finish queued work. Without this, the GPU would keep working through the pause."""
    if torch.backends.mps.is_available():
        torch.mps.synchronize()


def rest(started: float) -> None:
    """Pause after a batch so that work takes only DUTY of the time. Call wait_for_gpu first."""
    time.sleep((time.time() - started) * (1 / DUTY - 1))


class Sampler:
    def __init__(self, frames: data.Frames, config: dict):
        self.frames, self.config = frames, config
        signn = [row for row in frames.clips["signn"] if not data.signn_held_out(row) and row["frames_with_hand"] > 8]
        self.rows = [
            row for row in frames.clips["train"]
            if row["frames_with_hand"] >= ctc_length(row["phrase"]) and row["signing_frames"] >= ctc_length(row["phrase"])
        ]
        print(f"{len(frames.clips['train']) - len(self.rows)} training clips are too short for CTC and are left out")
        self.by_signer: dict[str, list[dict]] = {}
        for row in self.rows:
            self.by_signer.setdefault(row["signer"], []).append(row)
        self.motion = {}
        if config["signn"]:
            self.motion = {letter: [row for row in signn if row["phrase"] == letter] for letter in "jz"}
            self.rows = self.rows + signn
        self.alphabet = "".join(sorted([*frames.stills, *self.motion]))
        self.words = sorted({
            word for row in frames.clips["train"] for word in row["phrase"].split()
            if len(word) > 1 and set(word) <= set(self.alphabet)
        })

    @staticmethod
    def timing(generator: np.random.Generator) -> tuple[float, float]:
        """Time between frames: the page's 15 per second, or slower and uneven as on a busy computer."""
        interval = model.FRAME_MS if generator.random() < 0.55 else generator.uniform(model.FRAME_MS, 130)
        return interval, 0.0 if generator.random() < 0.5 else generator.uniform(0, 0.3)

    def clip(self, row: dict, generator: np.random.Generator) -> data.Sample:
        sample = data.whole_clip(self.frames, row, tail=int(generator.integers(3, 16)))
        kind = generator.random()
        slowdown = 1.0 if kind < 0.3 else math.exp(generator.uniform(*np.log((0.75, 1.35) if kind < 0.75 else (1.35, 4.0))))
        slowdown = min(slowdown, max(1.0, self.config["longest_sample"] / len(sample)))
        changed = data.change_speed(sample, slowdown, generator, *self.timing(generator))
        if (changed.first >= 0).sum() >= 1.2 * ctc_length(row["phrase"]):
            sample = changed
        if generator.random() < 0.3:
            sample.first, sample.second = sample.first.copy(), sample.second.copy()
            for _ in range(generator.integers(1, 4)):
                at, size = generator.integers(len(sample)), generator.integers(1, 6)
                sample.first[at:at + size] = sample.second[at:at + size] = -1
        return sample

    def made_up(self, generator: np.random.Generator) -> data.Sample:
        text = data.random_text(generator, self.words, 0.7, self.alphabet)
        interval, jitter = self.timing(generator)
        return data.spell(
            self.frames, text, generator, (150, 2500), self.motion, rest=self.frames.clips["train"], rest_share=0.5,
            interval=interval, jitter=jitter, tail=int(generator.integers(3, 16)),
        )

    def idle(self, generator: np.random.Generator) -> data.Sample:
        """Nothing is signed: no hand, then a waiting hand that moves or rests, in any order."""
        parts = []
        for _ in range(generator.integers(1, 4)):
            length = int(generator.integers(10, 75))
            waiting = data.rest_rows(self.frames, self.rows[generator.integers(len(self.rows))])
            index = np.full(length, -1)
            if len(waiting) > 1 and generator.random() < 0.7:
                index = np.concatenate([waiting, np.full(length, waiting[-1])])
            parts.append(data.Sample(index, index, np.zeros(len(index), np.float32), model.FRAME_MS * np.arange(len(index)), ""))
        return data.join(parts)

    def one(self, row: dict, generator: np.random.Generator) -> data.Sample:
        if generator.random() < self.config["idle_share"]:
            return self.idle(generator)
        if generator.random() < self.config["made_up_share"]:
            sample = self.made_up(generator)
        else:
            sample = self.clip(row, generator)
            if generator.random() < self.config["join_share"] and len(sample) < self.config["longest_sample"] // 2:
                others = self.by_signer.get(row["signer"], self.rows)
                other = self.clip(others[generator.integers(len(others))], generator)
                sample = data.join([sample, other], pause_ms=generator.uniform(70, 800))
        longest = self.config["longest_sample"] * 2
        if len(sample) > longest or not data.targets(sample.text):
            return data.whole_clip(self.frames, self.rows[generator.integers(len(self.rows))])
        return sample

    def epoch(self, number: int):
        """Batches of similar length. The seed and epoch number decide every sample."""
        generator = np.random.default_rng([self.config["seed"], number])
        order = generator.permutation(len(self.rows))
        for start in range(0, len(order), 1024):
            samples = [self.one(self.rows[index], generator) for index in order[start:start + 1024]]
            samples.sort(key=len)
            batches, current = [], []
            for sample in samples:
                if current and len(sample) * (len(current) + 1) > self.config["batch_frames"]:
                    batches.append(current)
                    current = []
                current.append(sample)
            batches.append(current)
            for index in generator.permutation(len(batches)):
                yield collate(batches[index])


def collate(samples: list[data.Sample]) -> dict:
    length = max(len(sample) for sample in samples)
    shape = (len(samples), length)
    first, second = np.full(shape, -1), np.full(shape, -1)
    blend, time_ms = np.zeros(shape, np.float32), np.zeros(shape, np.float32)
    shift = np.zeros((*shape, 2), np.float32)
    for row, sample in enumerate(samples):
        size = len(sample)
        first[row, :size], second[row, :size], blend[row, :size] = sample.first, sample.second, sample.blend
        time_ms[row, :size] = sample.time_ms - sample.time_ms[0]
        time_ms[row, size:] = time_ms[row, size - 1]
        if sample.shift is not None:
            shift[row, :size] = sample.shift
    return {
        "first": first, "second": second, "blend": blend, "time_ms": time_ms, "shift": shift,
        "lengths": [len(sample) for sample in samples], "texts": [sample.text for sample in samples],
    }


class Inputs:
    """Build network inputs on the GPU from row numbers, with random changes for training."""

    def __init__(self, frames: data.Frames, device: str):
        self.device = device
        self.shape = torch.from_numpy(np.nan_to_num(frames.shape)).to(device)
        self.position = torch.from_numpy(frames.position).to(device)
        self.seen = torch.from_numpy(frames.seen).to(device)

    def __call__(self, batch: dict, mirror_share: float | None = None, noise: bool = False) -> torch.Tensor:
        """mirror_share is None for evaluation: nothing is changed."""
        move = lambda name: torch.from_numpy(batch[name]).to(self.device)
        first, second = move("first"), move("second")
        seen = first >= 0
        first, second = first.clamp_min(0), second.clamp_min(0)
        blend = move("blend")[..., None]
        shape = torch.lerp(self.shape[first].float(), self.shape[second].float(), blend[..., None])
        position = torch.lerp(self.position[first], self.position[second], blend)
        position = torch.cat([position[..., :2] + move("shift") * position[..., 2:].exp(), position[..., 2:]], dim=-1)
        if mirror_share is not None:
            shape, position = self.change(shape, position, mirror_share)
        elif noise:
            shape = shape + 0.015 * torch.randn_like(shape)
        return model.frame_inputs(shape, position, seen, move("time_ms"))

    def change(self, shape, position, mirror_share):
        """Mirror, turn, stretch, and shake hands."""
        count, length = shape.shape[:2]
        uniform = lambda limit, *size: (torch.rand(*size, device=self.device) * 2 - 1) * limit
        x, y, z = (uniform(limit, count) for limit in (0.25, 0.3, 0.25))
        one, zero = torch.ones_like(x), torch.zeros_like(x)
        grid = lambda *values: torch.stack(values, dim=-1).view(count, 3, 3)
        turn_z = grid(z.cos(), -z.sin(), zero, z.sin(), z.cos(), zero, zero, zero, one)
        turn_x = grid(one, zero, zero, zero, x.cos(), -x.sin(), zero, x.sin(), x.cos())
        turn_y = grid(y.cos(), zero, y.sin(), zero, one, zero, -y.sin(), zero, y.cos())
        side = torch.where(torch.rand(count, device=self.device) < mirror_share, -1.0, 1.0)
        mirror = torch.stack([side, one, one], dim=-1)
        stretch = 1 + uniform(0.1, count, 3)
        turn = turn_z @ turn_y @ turn_x * (stretch * mirror).unsqueeze(1)
        shape = torch.einsum("btpk,bjk->btpj", shape, turn)
        level = 0.03 * torch.rand(count, 1, 1, 1, device=self.device)
        # A steady error per finger joint and a new one per frame.
        shape = shape + level * torch.randn_like(shape) + 0.02 * torch.randn(count, 1, 21, 3, device=self.device)
        shape = shape - shape[:, :, :1]
        shape = shape / shape[:, :, 9:10].norm(dim=-1, keepdim=True).clamp_min(1e-4)
        flat = position[..., :2] * mirror[:, None, :2]
        flat = torch.einsum("btk,bjk->btj", flat, turn_z[:, :2, :2])
        flat = flat + 0.02 * torch.randn_like(flat) * position[..., 2:].exp()
        return shape, torch.cat([flat, position[..., 2:]], dim=-1)


@torch.no_grad()
def predict(network, inputs: Inputs, samples: list[data.Sample], batch_frames: int = 30_000, noise: bool = False) -> list[np.ndarray]:
    """Log probabilities per frame. Every layer is causal, so this equals feeding frames one by one."""
    network.eval()
    order = sorted(range(len(samples)), key=lambda index: len(samples[index]))
    results: list = [None] * len(samples)
    while order:
        count = max(1, min(len(order), batch_frames // max(1, len(samples[order[-1]]))))
        chosen, order = order[-count:], order[:-count]
        began = time.time()
        output = network(inputs(collate([samples[index] for index in chosen]), noise=noise)).float().cpu().numpy()
        for row, index in enumerate(chosen):
            results[index] = output[row, :len(samples[index])]
        rest(began)
    return results


def held_samples(frames: data.Frames, count: int, seed: int, motion: dict, hold_ms=(500, 2000), spaces: bool = False) -> list[data.Sample]:
    """Slow spelling of random letters from still photos that training never used."""
    generator = np.random.default_rng([seed, 99])
    alphabet = sorted([*frames.stills, *motion])
    samples = []
    for _ in range(count):
        text = "".join(generator.choice(alphabet, 6))
        if spaces:
            text = text[:3] + " " + text[3:]
        samples.append(data.spell(frames, text, generator, hold_ms, motion))
    return samples


def input_statistics(sampler: Sampler, inputs: Inputs, batches: int = 20) -> tuple[torch.Tensor, torch.Tensor]:
    columns = []
    for number, batch in enumerate(sampler.epoch(10_000)):
        if number == batches:
            break
        values = inputs(batch, mirror_share=0.5)
        columns.append(values[values[..., model.SHAPE_FEATURES + 3] > 0].cpu())
    values = torch.cat(columns)
    return values.mean(0), values.std(0).clamp_min(0.02)


def prefetch(iterator, size: int = 4):
    """Prepare batches in one background thread."""
    with ThreadPoolExecutor(1) as pool:
        waiting = [pool.submit(next, iterator, None) for _ in range(size)]
        while (batch := waiting.pop(0).result()) is not None:
            waiting.append(pool.submit(next, iterator, None))
            yield batch


def train(name: str, config: dict, validation_clips: int) -> None:
    torch.manual_seed(config["seed"])
    # Leave the processor to other programs. The GPU does most of the work.
    torch.set_num_threads(1)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    folder = RUNS / name
    folder.mkdir(parents=True, exist_ok=True)
    stills = dict(np.load(data.PREPARED / "stills.npz"))
    training = data.Frames({name: data.load_prepared(data.PREPARED / name) for name in ("train", "signn")}, stills, "train")
    checking = data.Frames({name: data.load_prepared(data.PREPARED / name) for name in ("validation", "signn")}, stills, "validation")
    test_clips = json.loads((data.PREPARED / "test/clips.json").read_text())
    chosen = choose_validation(checking, test_clips)
    picked = np.random.default_rng(0).permutation(len(chosen))[:validation_clips]
    clip_samples = [data.whole_clip(checking, chosen[index]) for index in picked]
    held_motion = {
        letter: [row for row in checking.clips["signn"] if row["phrase"] == letter and data.signn_held_out(row) and row["frames_with_hand"] > 8]
        for letter in "jz"
    }
    held = held_samples(checking, 150, 0, held_motion)

    sampler = Sampler(training, config)
    inputs, checking_inputs = Inputs(training, device), Inputs(checking, device)
    for table in (training, checking):
        del table.shape, table.position
    network = model.SequenceModel(**{key: config[key] for key in ("width", "conv_layers", "kernel", "recurrent_layers", "dropout")}).to(device)
    network.mean[:], network.scale[:] = (values.to(device) for values in input_statistics(sampler, inputs))
    average = torch.optim.swa_utils.AveragedModel(network, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(config["average"]))
    print(f"{sum(p.numel() for p in network.parameters()):,} parameters on {device}", flush=True)
    decay = [p for p in network.parameters() if p.ndim > 1]
    plain = [p for p in network.parameters() if p.ndim <= 1]
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": config["weight_decay"]}, {"params": plain, "weight_decay": 0.0}], lr=config["learning_rate"],
    )
    steps_per_epoch = None
    log, step, saved = [], 0, {}
    state = folder / "state.pt"
    if state.exists():
        # A long run can be split. Every epoch's samples depend only on the seed and epoch number.
        saved = torch.load(state, map_location=device)
        if saved["config"] != config:
            raise SystemExit(f"{folder} holds a run with other settings")
        network.load_state_dict(saved["network"])
        average.load_state_dict(saved["average"])
        optimizer.load_state_dict(saved["optimizer"])
        log, step, steps_per_epoch = saved["log"], saved["step"], saved["steps_per_epoch"]
        print(f"continuing after epoch {len(log)}, batch {len(saved.get('losses', []))}", flush=True)
    def save(losses: list[float], seconds: float) -> None:
        partial = state.with_suffix(".tmp")
        torch.save({
            "config": config, "network": network.state_dict(), "average": average.state_dict(), "optimizer": optimizer.state_dict(),
            "log": log, "step": step, "steps_per_epoch": steps_per_epoch, "losses": losses, "seconds": seconds,
        }, partial)
        partial.replace(state)

    # "kill PID" or Ctrl+C saves and stops after the current batch. The same command continues.
    stopping = []
    for name_of_signal in (signal.SIGTERM, signal.SIGINT):
        signal.signal(name_of_signal, lambda *_: stopping.append(True))
    for epoch in range(len(log), config["epochs"]):
        network.train()
        losses, seconds = saved.get("losses", []), saved.get("seconds", 0.0)
        saved = {}
        done, batches, last_save = len(losses), 0, time.time()
        for batch in prefetch(sampler.epoch(epoch)):
            if batches < done:  # Already trained on before a pause.
                batches += 1
                continue
            started = time.time()
            progress = (epoch + min(1.0, batches / steps_per_epoch if steps_per_epoch else 0.0)) / config["epochs"]
            warmup = min(1.0, (step + 1) / 400)
            for group in optimizer.param_groups:
                group["lr"] = config["learning_rate"] * warmup * (0.02 + 0.98 * (1 + math.cos(math.pi * progress)) / 2)
            output = network(inputs(batch, mirror_share=config["mirror_share"]))
            labels = [data.targets(text) for text in batch["texts"]]
            loss = torch.nn.functional.ctc_loss(
                output.transpose(0, 1).cpu().float(), torch.tensor([label for row in labels for label in row]),
                torch.tensor(batch["lengths"]), torch.tensor([len(row) for row in labels]), blank=model.BLANK, zero_infinity=True,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), 2.0)
            optimizer.step()
            average.update_parameters(network)
            losses.append(loss.item())
            batches += 1
            step += 1
            wait_for_gpu()
            seconds += time.time() - started
            if stopping or time.time() - last_save > SAVE_EVERY_SECONDS:
                save(losses, seconds)
                last_save = time.time()
            if stopping:
                raise SystemExit(f"paused in epoch {epoch + 1} after batch {batches}")
            rest(started)
        steps_per_epoch = batches
        row = {"epoch": epoch + 1, "loss": round(float(np.mean(losses)), 4), "seconds": round(seconds, 1)}
        if epoch % 2 == 1 or epoch + 1 == config["epochs"]:
            network_to_check = average.module if step > 2000 else network
            for key, samples in (("validation_cer", clip_samples), ("held_cer", held)):
                texts = [greedy_text(output) for output in predict(network_to_check, checking_inputs, samples, noise=key == "held_cer")]
                row[key] = round(error_rate([sample.text for sample in samples], texts), 4)
            row["example"] = [clip_samples[0].text, greedy_text(predict(network_to_check, checking_inputs, clip_samples[:1])[0])]
            torch.save({"network": network_to_check.state_dict(), "config": config, "epoch": epoch + 1}, folder / "model.pt")
        log.append(row)
        save([], 0.0)
        minutes = round(sum(entry["seconds"] for entry in log) / 60, 1)
        (folder / "log.json").write_text(json.dumps({"config": config, "training_minutes": minutes, "epochs": log}, indent=1))
        print(row, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--validation-clips", type=int, default=1000)
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    arguments = parser.parse_args()
    config = dict(CONFIG)
    for item in arguments.set:
        key, value = item.split("=", 1)
        if key not in config:
            parser.error(f"unknown setting {key}")
        config[key] = json.loads(value)
    train(arguments.name, config, arguments.validation_clips)


if __name__ == "__main__":
    main()
