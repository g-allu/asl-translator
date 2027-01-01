"""Run the held-out test images through the browser recognizer and compare it with Python."""

from __future__ import annotations

import argparse
from collections import Counter
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from threading import Event, Thread

import numpy as np
from PIL import Image, ImageOps

if __package__:
    from . import asl_model as asl
else:
    import asl_model as asl

FRONTEND = asl.ROOT.parent / "frontend"
REPORT = asl.REPORTS / "browser_test_metrics.json"
CHROME_LOCATIONS = (
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "google-chrome", "chromium", "chrome",
)
CLIP_SIZE = (640, 480)
CLIP_FRAMES = 30
# Loads the same files as the real page, then reports one result per image.
PAGE = """<!doctype html><meta charset="utf-8"><title>Browser evaluation</title>
<script src="/asl-classifier.js"></script><script src="/hand-recognizer.js"></script>
<script type="module">
const send = body => fetch("/results", { method: "POST", body: JSON.stringify(body) });
try {
  const recognizer = await loadHandRecognizer();
  const canvas = document.createElement("canvas");
  const context = canvas.getContext("2d");
  const results = [];
  for (const row of await (await fetch("/rows")).json()) {
    const image = await createImageBitmap(await (await fetch(`/images/${row}`)).blob());
    canvas.width = image.width;
    canvas.height = image.height;
    context.drawImage(image, 0, 0);
    const started = performance.now();
    const { status, letter, confidence } = recognizer.recognize(canvas);
    results.push({ row, status, letter, confidence, milliseconds: performance.now() - started });
  }
  await send({ results, userAgent: navigator.userAgent });
} catch (error) {
  await send({ error: String(error?.stack || error) });
}
</script>"""


def find_chrome() -> str:
    for candidate in (os.environ.get("CHROME_PATH"), *CHROME_LOCATIONS):
        found = shutil.which(candidate) if candidate else None
        if found:
            return found
    raise FileNotFoundError("Chrome was not found. Set CHROME_PATH to its executable")


class Handler(SimpleHTTPRequestHandler):
    """Serve the frontend, the test images, and one place to post results. Local only."""

    def __init__(self, *args, images, received, finished, **kwargs):
        self.images, self.received, self.finished = images, received, finished
        super().__init__(*args, directory=str(FRONTEND), **kwargs)

    def reply(self, content: bytes, kind: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self):
        if self.path == "/evaluate":
            self.reply(PAGE.encode(), "text/html")
        elif self.path == "/rows":
            self.reply(json.dumps(list(self.images)).encode(), "application/json")
        elif self.path.startswith("/images/"):
            self.reply(self.images[int(self.path.rsplit("/", 1)[1])], "image/jpeg")
        else:
            super().do_GET()

    def do_POST(self):
        self.received.update(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        self.reply(b"", "text/plain")
        self.finished.set()

    def log_message(self, *args):
        pass


def run_browser(images: dict[int, bytes], timeout: float) -> dict:
    received, finished = {}, Event()
    handler = partial(Handler, images=images, received=received, finished=finished)
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server, tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
        Thread(target=server.serve_forever, daemon=True).start()
        browser = subprocess.Popen(
            [find_chrome(), "--headless=new", f"--user-data-dir={profile}", "--no-first-run",
             "--disable-background-networking", f"http://127.0.0.1:{server.server_port}/evaluate"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        try:
            if not finished.wait(timeout):
                raise TimeoutError(f"The browser did not finish within {timeout:.0f} seconds")
        finally:
            browser.terminate()
            browser.wait(10)
            server.shutdown()
    if "error" in received:
        raise RuntimeError(f"Browser evaluation failed: {received['error']}")
    return received


def summary(truth: np.ndarray, predicted: np.ndarray, statuses: np.ndarray) -> dict:
    metrics = asl.metrics_for(truth, predicted)
    detected = np.isin(statuses, ("ok", "recognized", "uncertain"))
    return {
        "accepted_predictions": metrics["accepted_predictions"],
        "accepted_letter_precision": metrics["accepted_letter_precision"],
        "recall_all_images": metrics["supported_recall"],
        "recall_when_hand_detected": float((predicted == truth)[detected].mean()),
        "hands_detected": int(detected.sum()),
        "statuses": dict(Counter(statuses.tolist())),
        "recall_by_letter": {letter: values["recall"] for letter, values in metrics["per_letter"].items()},
    }


def evaluate(timeout: float, report_path: Path) -> None:
    data, bundle = asl.load_features(), asl.load_model()
    test_rows = json.loads(asl.SPLITS.read_text())["splits"]["test"]
    chosen = np.isin(data["rows"], test_rows)
    rows, truth = data["rows"][chosen], data["labels"][chosen]
    python_letters, python_scores = asl.model_predictions(bundle["model"], data["features"][chosen], bundle["metadata"]["threshold"])
    wanted = set(rows.tolist())
    images = {row: content for row, _, content in asl.source_rows() if row in wanted}
    received = run_browser({int(row): images[row] for row in rows}, timeout)
    results = received["results"]
    if [result["row"] for result in results] != rows.tolist():
        raise RuntimeError("The browser did not return one result per test image")
    browser_letters = np.asarray([result["letter"] or "REJECT" for result in results])
    browser_statuses = np.asarray([result["status"] for result in results])
    times = np.asarray([result["milliseconds"] for result in results])
    both = (data["statuses"][chosen] == "ok") & np.asarray([result["confidence"] is not None for result in results])
    score_changes = np.abs(np.asarray([result["confidence"] or 0 for result in results]) - python_scores)[both]
    python = summary(truth, python_letters, data["statuses"][chosen])
    browser = summary(truth, browser_letters, browser_statuses)
    report = {
        "samples": len(rows), "python": python, "browser": browser,
        "difference_in_points": {
            name: round(100 * (browser[name] - python[name]), 3)
            for name in ("accepted_letter_precision", "recall_all_images", "recall_when_hand_detected")
        },
        "same_decision": int((browser_letters == python_letters).sum()),
        "different_accepted_letters": int(((browser_letters != python_letters) & (browser_letters != "REJECT") & (python_letters != "REJECT")).sum()),
        "confidence_difference": {"median": float(np.median(score_changes)), "max": float(score_changes.max())},
        "milliseconds_per_image": {"median": float(np.median(times)), "p95": float(np.percentile(times, 95))},
        "user_agent": received["userAgent"], "model_sha256": asl.sha256(asl.MODEL),
        "note": "Held-out dataset images, not live webcam results.",
    }
    asl.write_json(report_path, report)
    print(json.dumps(report, indent=2))
    print(f"Saved {report_path}")


def write_camera_clip(letter: str, path: Path) -> None:
    """Make a still clip for Chrome's fake camera from a test image that Python recognizes."""
    data, bundle = asl.load_features(), asl.load_model()
    chosen = np.isin(data["rows"], json.loads(asl.SPLITS.read_text())["splits"]["test"]) & (data["labels"] == letter)
    letters, scores = asl.model_predictions(bundle["model"], data["features"][chosen], bundle["metadata"]["threshold"])
    correct = np.flatnonzero((letters == letter) & ~data["padded"][chosen])
    if not len(correct):
        raise ValueError(f"No recognized test image for {letter}")
    row = int(data["rows"][chosen][correct[scores[correct].argmax()]])
    content = next(content for index, _, content in asl.source_rows() if index == row)
    with Image.open(io.BytesIO(content)) as image:
        frame = ImageOps.pad(image.convert("RGB"), CLIP_SIZE).convert("YCbCr")
    luma, blue, red = frame.split()
    half = (CLIP_SIZE[0] // 2, CLIP_SIZE[1] // 2)
    pixels = luma.tobytes() + blue.resize(half).tobytes() + red.resize(half).tobytes()
    header = f"YUV4MPEG2 W{CLIP_SIZE[0]} H{CLIP_SIZE[1]} F30:1 Ip A1:1 C420jpeg\n".encode()
    path.write_bytes(header + (b"FRAME\n" + pixels) * CLIP_FRAMES)
    print(f"Saved {path} from test row {row}. Do not commit it: it contains a dataset image.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout", type=float, default=600, help="seconds to wait for the browser")
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--camera-clip", nargs=2, metavar=("LETTER", "PATH"), help="only write a fake camera clip for scripts/browser_check.mjs")
    arguments = parser.parse_args()
    if arguments.camera_clip:
        letter, path = arguments.camera_clip
        write_camera_clip(letter.upper(), Path(path))
    else:
        evaluate(arguments.timeout, arguments.report)


if __name__ == "__main__":
    main()
