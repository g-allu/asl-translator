
const test = require("node:test");
const assert = require("node:assert/strict");

const {
  setup,
  recognize,
  sendFrame,
  createCameraStream,
  createRecognizer
} = require("./frontend.test.cjs");

function prediction(letter, confidence = 0.95) {
  return {
    status: "recognized",
    letter,
    confidence
  };
}

// TEST 1: All currently supported ASL letters.

const STATIC_LETTERS = "ABCDEFGHIKLMNOPQRSTUVWXY";

test("All 24 static letters can be added", () => {
  const { elements: e, sandbox } = setup();

  for (const letter of STATIC_LETTERS) {
    recognize(sandbox, letter);
    e.addLetter.click();
  }

  assert.equal(e.transcript.textContent, STATIC_LETTERS);
});

test("Motion letters J and Z cannot be added", () => {
  const { elements: e, sandbox } = setup();

  for (const letter of ["J", "Z"]) {
    recognize(sandbox, letter);
    e.addLetter.click();
  }

  assert.equal(e.transcript.textContent, "No translation yet");
});

test("Model letters replace the default list and ignore bad entries", async () => {
  const { elements: e, sandbox } = setup({
    loadHandRecognizer: async () =>
      createRecognizer({ letters: ["A", "B", "j", "ZZ", 7, "Z"] })
  });

  await sandbox.loadModel();

  assert.equal(e.modelStatus.textContent, "Model ready: A, B, Z");

  recognize(sandbox, "Z");
  e.addLetter.click();
  recognize(sandbox, "C");
  e.addLetter.click();

  assert.equal(e.transcript.textContent, "Z");
});

test("A model without a usable letter list keeps the default letters", async () => {
  const { elements: e, sandbox } = setup({
    loadHandRecognizer: async () => createRecognizer({ letters: ["?", ""] })
  });

  await sandbox.loadModel();

  assert.equal(
    e.modelStatus.textContent,
    "Model ready: 24 letters (all except J and Z)"
  );
});

// TEST 2: Repeated predictions should not rewrite live regions.

test("Stable recognition does not repeat unchanged announcements", () => {
  const { elements: e, sandbox } = setup();

  recognize(sandbox, "A");

  const initialLetterWrites = e.detectedLetter.textWrites;
  const initialStatusWrites = e.recognitionStatus.textWrites;
  const initialTranscriptWrites = e.transcript.textWrites;
  const initialConfidenceWrites = e.confidenceText.textWrites;

  for (let i = 0; i < 10; i++) {
    sandbox.displayRecognitionResult(
      prediction("A")
    );
  }

  assert.equal(
    e.detectedLetter.textWrites,
    initialLetterWrites
  );

  assert.equal(
    e.recognitionStatus.textWrites,
    initialStatusWrites
  );

  assert.equal(
    e.transcript.textWrites,
    initialTranscriptWrites
  );

  assert.equal(
    e.confidenceText.textWrites,
    initialConfidenceWrites
  );
});

// TEST 3: A different letter replaces the current one only after winning the window.

test("A different prediction must win the vote window", () => {
  const { elements: e, sandbox } = setup();

  recognize(sandbox, "A");

  assert.equal(e.detectedLetter.textContent, "A");

  sendFrame(sandbox, prediction("B"));

  // One B frame is not enough to replace A.
  assert.equal(e.detectedLetter.textContent, "A");
  assert.equal(e.addLetter.disabled, false);

  sendFrame(sandbox, prediction("B"));
  sendFrame(sandbox, prediction("B"));

  assert.equal(e.addLetter.disabled, false);
  assert.equal(e.detectedLetter.textContent, "B");
});

// TEST 4: A short dropout keeps the letter; a long one clears it.

test("Letter survives a short dropout and clears after a long one", () => {
  const { elements: e, sandbox } = setup();

  recognize(sandbox, "C");

  sendFrame(sandbox, { status: "no_hand" });
  sendFrame(sandbox, { status: "no_hand" });

  // 400 ms without C is within the 600 ms hold.
  assert.equal(e.detectedLetter.textContent, "C");
  assert.equal(e.addLetter.disabled, false);
  assert.equal(
    e.recognitionStatus.textContent,
    "Show one hand to the camera"
  );

  sendFrame(sandbox, { status: "no_hand" });
  sendFrame(sandbox, { status: "no_hand" });

  // 800 ms without C clears it.
  assert.equal(e.detectedLetter.textContent, "—");
  assert.equal(e.addLetter.disabled, true);

  recognize(sandbox, "C");

  assert.equal(e.addLetter.disabled, false);
  assert.equal(e.detectedLetter.textContent, "C");
});

test("Single stray frames do not clear or flip the letter", () => {
  const { elements: e, sandbox } = setup();

  recognize(sandbox, "B");

  for (const result of [
    prediction("R", 0.6),
    { status: "uncertain", confidence: 0.4 },
    prediction("B"),
    { status: "multiple_hands" },
    prediction("B")
  ]) {
    sendFrame(sandbox, result);
    assert.equal(e.detectedLetter.textContent, "B");
    assert.equal(e.addLetter.disabled, false);
  }
});

test("Alternating letters with no majority show nothing", () => {
  const { elements: e, sandbox } = setup();

  for (let frame = 0; frame < 10; frame++) {
    sendFrame(sandbox, prediction(frame % 2 ? "N" : "M"));
  }

  assert.equal(e.detectedLetter.textContent, "—");
  assert.equal(e.addLetter.disabled, true);
  assert.equal(e.recognitionStatus.textContent, "Hold the sign steady");
});

// TEST 5: Recognition handles empty or malformed responses.

test("Malformed prediction responses are rejected safely", () => {
  const { elements: e, sandbox } = setup();

  recognize(sandbox, "L");

  for (const result of [
    null,
    undefined,
    {},
    { status: "recognized" },
    { status: "recognized", letter: "L", confidence: "0.95" },
    { status: "recognized", letter: "L", confidence: NaN },
    { status: "recognized", letter: "L", confidence: -1 }
  ]) {
    assert.doesNotThrow(() => {
      sandbox.displayRecognitionResult(result);
    });

    assert.equal(e.addLetter.disabled, true);
    assert.equal(e.detectedLetter.textContent, "—");
  }
});

// TEST 6: Recognition handles multiple hands.

test("Multiple hands produce helpful feedback", () => {
  const { elements: e, sandbox } = setup();

  sandbox.displayRecognitionResult({
    status: "multiple_hands"
  });

  assert.equal(
    e.recognitionStatus.textContent,
    "Please show only one hand"
  );

  assert.equal(e.addLetter.disabled, true);
});

// TEST 7: Camera disconnection releases resources.

test("Camera disconnection stops recognition safely", async () => {
  const { elements: e, stream } = setup();

  await e.startCamera.click();

  const disconnect = stream.track.onended;

  assert.equal(typeof disconnect, "function");

  disconnect();

  assert.equal(e.cameraStatus.textContent, "Camera Off");
  assert.equal(e.camera.srcObject, null);
  assert.equal(stream.track.stopped, true);
  assert.equal(e.startCamera.disabled, false);
  assert.equal(e.stopCamera.disabled, true);

  assert.match(
    e.errorMessage.textContent,
    /Camera connection ended/
  );
});

// TEST 8: Camera stops when leaving the page.

test("Leaving the page releases the camera", async () => {
  const {
    elements: e,
    stream,
    windowEvents,
    sandbox
  } = setup();

  await e.startCamera.click();

  recognize(sandbox, "Y");
  e.addLetter.click();

  const pagehide = windowEvents.get("pagehide");

  assert.equal(typeof pagehide, "function");

  pagehide();

  assert.equal(e.cameraStatus.textContent, "Camera Off");
  assert.equal(stream.track.stopped, true);
  assert.equal(e.camera.srcObject, null);
  assert.equal(e.transcript.textContent, "Y");
});

// TEST 9: Restarting camera creates a fresh session.

test("Camera can restart without reusing a stopped stream", async () => {
  const firstStream = createCameraStream();
  const secondStream = createCameraStream();

  let requests = 0;

  const { elements: e } = setup({
    getUserMedia: async () => {
      requests++;
      return requests === 1
        ? firstStream
        : secondStream;
    }
  });

  await e.startCamera.click();

  assert.equal(e.camera.srcObject, firstStream);

  e.stopCamera.click();

  assert.equal(firstStream.track.stopped, true);

  await e.startCamera.click();

  assert.equal(requests, 2);
  assert.equal(e.camera.srcObject, secondStream);
  assert.equal(secondStream.track.stopped, false);

  e.stopCamera.click();

  assert.equal(secondStream.track.stopped, true);
});

// TEST 10: The model is large, so it must be downloaded only once.

test("Starting the camera while the model loads shares one download", async () => {
  let finish;
  let loads = 0;

  const { elements: e, sandbox } = setup({
    loadHandRecognizer: () => {
      loads++;
      return new Promise(resolve => { finish = resolve; });
    }
  });

  assert.equal(e.modelStatus.textContent, "Loading recognition model…");

  await e.startCamera.click();

  assert.equal(loads, 1);
  assert.equal(e.cameraStatus.textContent, "Camera Active");
  assert.equal(e.recognitionStatus.textContent, "Loading recognition model…");

  finish(createRecognizer());
  await new Promise(resolve => setImmediate(resolve));

  assert.equal(
    e.modelStatus.textContent,
    "Model ready: 24 letters (all except J and Z)"
  );
  assert.equal(await sandbox.loadModel(), true);
  assert.equal(loads, 1);

  e.stopCamera.click();
});

test("A failed model download is reported and retried", async () => {
  let loads = 0;

  const { elements: e, timers } = setup({
    loadHandRecognizer: async () => {
      loads++;

      if (loads < 3) {
        throw new TypeError("Failed to fetch");
      }

      return createRecognizer();
    }
  });

  const flush = () => new Promise(resolve => setImmediate(resolve));

  await flush();
  assert.equal(
    e.modelStatus.textContent,
    "Model could not be loaded. Start the camera to retry."
  );

  await e.startCamera.click();
  await flush();

  assert.equal(loads, 2);
  assert.match(e.errorMessage.textContent, /Cannot load the recognition model/);

  const [id, timer] = [...timers.entries()].at(-1);
  assert.equal(timer.delay, 2000);
  timers.delete(id);
  timer.callback();
  await flush();

  assert.equal(loads, 3);
  assert.equal(e.errorMessage.textContent, "");
  assert.equal(
    e.modelStatus.textContent,
    "Model ready: 24 letters (all except J and Z)"
  );

  e.stopCamera.click();
});

// Regression: successful results must reach the recognition display.
// A stale reference once made every successful result fall into the
// "Recognition unavailable" retry path.

test("Recognized camera frames lock in a letter and draw the hand", async () => {
  const hands = [[{ x: 0.5, y: 0.5 }]];
  let frames = 0;

  const { elements: e, sandbox, timers, drawnHands } = setup({
    loadHandRecognizer: async () => createRecognizer({
      recognize() {
        frames++;
        return { status: "recognized", letter: "D", confidence: 0.9, hands };
      }
    })
  });

  Object.assign(e.camera, {
    videoWidth: 640,
    videoHeight: 480,
    readyState: 4
  });

  await e.startCamera.click();

  // Run the scheduled frames, as the browser would.
  for (let frame = 0; frame < 8; frame++) {
    await new Promise(resolve => setImmediate(resolve));

    const [id, timer] = [...timers.entries()].at(-1);

    assert.ok(timer.delay < 100, "a successful frame must not trigger the retry delay");

    timers.delete(id);
    sandbox.performance.advance(timer.delay);
    timer.callback();
  }

  await new Promise(resolve => setImmediate(resolve));

  assert.ok(frames >= 8);
  assert.equal(e.errorMessage.textContent, "");
  assert.equal(
    e.modelStatus.textContent,
    "Model ready: 24 letters (all except J and Z)"
  );
  assert.equal(e.detectedLetter.textContent, "D");
  assert.equal(e.addLetter.disabled, false);
  assert.equal(drawnHands.at(-1), hands);

  e.stopCamera.click();

  // Compared by length because the array comes from another VM context.
  assert.equal(drawnHands.at(-1).length, 0);
});

test("A broken skeleton overlay does not stop recognition or camera cleanup", async () => {
  const { elements: e, sandbox, stream, timers } = setup({
    drawHands() {
      throw new ReferenceError("drawHands is not defined");
    },
    loadHandRecognizer: async () => createRecognizer({
      recognize: () => ({
        status: "recognized", letter: "D", confidence: 0.9, hands: []
      })
    })
  });

  Object.assign(e.camera, { videoWidth: 640, videoHeight: 480, readyState: 4 });

  await e.startCamera.click();
  await new Promise(resolve => setImmediate(resolve));

  assert.equal(e.errorMessage.textContent, "");
  assert.equal(e.confidenceText.textContent, "Recognition confidence: 90%");

  e.stopCamera.click();

  assert.equal(e.cameraStatus.textContent, "Camera Off");
  assert.equal(e.startCamera.disabled, false);
  assert.equal(stream.track.stopped, true);
  assert.equal(timers.size, 0);
});

test("A stalled model download times out, retries, and ignores the late result", async () => {
  const loads = [];
  let lateCloses = 0;

  const { elements: e, timers } = setup({
    loadHandRecognizer: signal => new Promise(resolve => {
      loads.push({ signal, resolve });
    })
  });

  const flush = () => new Promise(resolve => setImmediate(resolve));
  const fire = async () => {
    const [id, timer] = [...timers.entries()].at(-1);
    timers.delete(id);
    timer.callback();
    await flush();
    return timer.delay;
  };

  await e.startCamera.click();
  await flush();
  assert.equal(loads.length, 1);

  assert.equal(await fire(), 180000);
  assert.equal(loads[0].signal.aborted, true);
  assert.match(e.errorMessage.textContent, /Cannot load the recognition model/);

  assert.equal(await fire(), 2000);
  assert.equal(loads.length, 2);

  loads[0].resolve(createRecognizer({ letters: ["A"], close() { lateCloses++; } }));
  await flush();
  assert.equal(lateCloses, 1);
  assert.equal(e.modelStatus.textContent, "Loading recognition model…");

  loads[1].resolve(createRecognizer());
  await flush();
  assert.equal(
    e.modelStatus.textContent,
    "Model ready: 24 letters (all except J and Z)"
  );
  assert.equal(e.errorMessage.textContent, "");

  e.stopCamera.click();
  assert.equal(timers.size, 0);
});

test("Stopping during a model retry does not claim that it is still retrying", async () => {
  const { elements: e, timers } = setup({
    loadHandRecognizer: async () => { throw new TypeError("Failed to fetch"); }
  });

  await new Promise(resolve => setImmediate(resolve));
  await e.startCamera.click();
  await new Promise(resolve => setImmediate(resolve));
  assert.match(e.modelStatus.textContent, /Retrying/);

  e.stopCamera.click();

  assert.equal(
    e.modelStatus.textContent,
    "Model not loaded. Start the camera to retry."
  );
  assert.equal(timers.size, 0);
});

test("A browser without WebGL gets a clear message and no retry loop", async () => {
  const { elements: e, stream, timers } = setup({
    loadHandRecognizer: async () => {
      const error = new Error("WebGL 2 is not available.");
      error.name = "NotSupportedError";
      throw error;
    }
  });

  const flush = () => new Promise(resolve => setImmediate(resolve));

  await flush();
  assert.match(e.modelStatus.textContent, /WebGL is off/);

  await e.startCamera.click();
  await flush();

  assert.match(e.errorMessage.textContent, /Turn on graphics acceleration/);
  assert.match(e.modelStatus.textContent, /WebGL is off/);
  assert.equal(e.cameraStatus.textContent, "Camera Off");
  assert.equal(stream.track.stopped, true);
  assert.equal(e.startCamera.disabled, false);
  assert.equal(timers.size, 0);
});
