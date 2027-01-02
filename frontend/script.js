// The page: camera and samples in, letters and words out.
//
// The camera and the samples both end in readFrame(), which passes one frame of hand
// points to the sequence model and the characters it reads to the word builder.
const { createSequenceReader } = AslSequence;
const { createWordBuilder } = AslWordBuilder;
const { createSuggester } = AslWords;
const { drawHands, drawSolidHand, handArea } = AslHandDrawing;

const element = id => document.getElementById(id);

const stage = element("stage");
const camera = element("camera");
const handOverlay = element("handOverlay");
const startButton = element("startCamera");
const stopButton = element("stopCamera");
const sampleButton = element("playSample");
const sampleChoice = element("sampleChoice");
const cameraStatus = element("cameraStatus");
const errorMessage = element("errorMessage");
const modelStatus = element("modelStatus");
const readingNow = element("readingNow");
const recognitionStatus = element("recognitionStatus");
const suggestionBox = element("suggestions");
const suggestionButtons = [0, 1, 2].map(index => element(`suggestion${index}`));
const noSuggestions = element("noSuggestions");
const sampleCredit = element("sampleCredit");
const transcript = element("transcript");
const transcriptStatus = element("transcriptStatus");
const undoButton = element("undo");
const addSpaceButton = element("addSpace");
const clearTextButton = element("clearText");
const characterChoices = [element("lettersOnly"), element("allCharacters")];

const canvas = document.createElement("canvas");
const context = canvas.getContext("2d");

const LETTERS_AND_SPACE = "abcdefghijklmnopqrstuvwxyz ";

// Recognition runs on the main thread, so leave time between frames for the page.
const FRAME_INTERVAL_MS = 66;
const MIN_PAUSE_MS = 15;
const RETRY_DELAY_MS = 2000;

// The first visit downloads about 24 MB, so allow for slow connections.
const LOAD_TIMEOUT_MS = 180000;

// Below this confidence, about one letter in four was wrong on validation clips,
// against one in twenty above it. See reports/word-building.
const UNSURE = 0.6;

// Empty frames after a sample, so that a late last letter still appears.
const SAMPLE_TAIL_FRAMES = 15;

// The hand on the empty stage: a B from the first sample.
const POSTER = { sample: 0, frame: 61 };

// A hint must hold this long before it replaces another, so screen readers are not
// flooded when a hand comes and goes.
const HINT_MS = 600;

// Waits before a failed download of the samples or the word list is tried again.
const RETRY_WAITS_MS = [3000, 10000, 30000];

// Suggestions do not change under a pointer that moved this recently.
const HOLD_SUGGESTIONS_MS = 2500;

const UNSUPPORTED_MESSAGE =
  "The camera cannot be read here because WebGL is off. Turn on graphics " +
  "acceleration or use another browser. The samples still work.";

const HINTS = {
  no_hand: "Show one hand to the camera",
  multiple_hands: "Show only one hand",
  invalid_landmarks: "Hand unclear. Move it a little",
  hand: "Reading"
};

const scriptAddress = document.currentScript.src;
// The version number also keeps models and word lists in step with the scripts.
const asset = name => {
  const address = new URL(name, scriptAddress);
  address.search = new URL(scriptAddress).search;
  return address.href;
};

const builder = createWordBuilder();
const updateExport = AslExport.initializeExport(window);

let source = null; // null, "camera", or "sample"
let generation = 0; // Goes up whenever the source changes, so late results are ignored.
let isStarting = false;
let cameraStream = null;
let frameTimer = null;

let letterModel = null; // The model file, kept to make a reader for other characters.
let reader = null;
let recognizer = null;
let browserUnsupported = false;
let samples = null;
let suggester = null;

let spelled = []; // The letters read since the last space, with their confidence.
let offered = null; // The word that the shown suggestions belong to.
let holdSuggestionsUntil = 0;
let hint = { text: "", since: 0 };

// --- Showing things ---

// Change text only when it is different, so screen readers do not repeat it.
function setText(target, value) {
  if (target.textContent !== value) {
    target.textContent = value;
  }
}

function setDisabled(target, disabled) {
  if (target.disabled !== disabled) {
    target.disabled = disabled;
  }
}

function showControls() {
  setDisabled(startButton, isStarting || source === "camera");
  setDisabled(stopButton, !isStarting && source === null);
  setDisabled(sampleButton, !reader || !samples || source === "sample");
  setDisabled(sampleChoice, !reader || !samples || source === "sample");
  stage.dataset.source = source ?? "none";
}

function showReading() {
  const last = builder.lastWord();

  readingNow.classList.toggle("empty", !last);

  if (!last) {
    setText(readingNow, "Letters appear here as you sign");
    return;
  }

  // Marks unsure letters only while the word is still exactly what was read.
  const asRead = spelled.map(({ character }) => character).join("") === last.word;

  readingNow.style.setProperty("--letters", Math.max(4, last.word.length));
  readingNow.replaceChildren(...[...last.word].map((character, index) => {
    const letter = document.createElement("span");
    letter.textContent = character;
    if (asRead && spelled[index].confidence < UNSURE) {
      letter.className = "unsure";
      letter.title = "The model was unsure about this letter";
    }
    return letter;
  }));
}

function showSuggestions() {
  const held = suggestionBox.contains(document.activeElement) ||
    performance.now() < holdSuggestionsUntil;

  if (held && offered) {
    return;
  }

  const last = builder.lastWord();
  const words = last && suggester
    ? suggester.suggest(last.word, { unfinished: !last.finished })
    : [];

  offered = words.length ? last : null;
  suggestionButtons.forEach((button, index) => {
    button.hidden = index >= words.length;
    setText(button, (words[index] ?? "").toUpperCase());
  });
  noSuggestions.hidden = words.length > 0;
}

function showText() {
  const { text } = builder;

  if (transcript.value !== text) {
    const { selectionStart, selectionEnd } = transcript;
    const editing = document.activeElement === transcript &&
      selectionStart < transcript.value.length;

    transcript.value = text;
    if (editing) {
      transcript.setSelectionRange(selectionStart, selectionEnd);
    } else {
      transcript.scrollTop = transcript.scrollHeight;
    }
  }

  setDisabled(undoButton, !builder.canUndo);
  setDisabled(addSpaceButton, !text || /\s$/.test(text));
  setDisabled(clearTextButton, !text);
  updateExport();
  showReading();
  showSuggestions();
}

// The drawing is optional, so a problem with it must not stop recognition.
function draw(drawing) {
  try {
    drawing();
  } catch (error) {
    console.error(error);
  }
}

// alone fits the picture to this one hand instead of the whole recording.
function showSampleHand(sample, frame, { alone = false } = {}) {
  const sharpness = Math.min(2, window.devicePixelRatio || 1);
  const width = Math.round(stage.clientWidth * sharpness);
  const height = Math.round(stage.clientHeight * sharpness);

  const area = alone
    ? handArea([frame.image], sample.aspect, width / height)
    : sample.area ??= handArea(
      sample.frames.map(({ image }) => image).filter(Boolean), sample.aspect, width / height
    );

  drawSolidHand(handOverlay, frame.image, {
    aspect: sample.aspect, area, width, height, depth: frame.world
  });
}

function showHint(text) {
  const now = performance.now();

  if (hint.text !== text) {
    hint = { text, since: now };
  }
  if (now - hint.since >= HINT_MS) {
    setText(recognitionStatus, text);
  }
}

// A still hand on the empty stage.
function showPoster() {
  draw(() => {
    if (samples) {
      showSampleHand(samples[POSTER.sample], samples[POSTER.sample].frames[POSTER.frame], { alone: true });
    } else {
      drawHands(handOverlay, [], 4, 3);
    }
  });
}

// --- Reading ---

// frame: time in milliseconds, world and image points or null, and aspect.
function readFrame(frame) {
  const { added, confidence } = reader.push(frame);
  const before = builder.text;
  const changed = builder.push({ time: frame.time, seen: Boolean(frame.world), added });

  if (!changed) {
    return;
  }

  // A pause can add a space in the same frame as a new letter.
  if (/\s$/.test(before) || /\s/.test(builder.text.slice(before.length))) {
    spelled = [];
  }
  if (added && added !== " ") {
    spelled.push({ character: added.toUpperCase(), confidence });
  }
  // Screen readers hear whole words, not every letter.
  setText(transcriptStatus, /\s$/.test(builder.text) ? `Read ${builder.lastWord().word}` : "");
  showText();
}

function createReader() {
  reader = createSequenceReader(letterModel, {
    allowed: characterChoices[0].checked ? LETTERS_AND_SPACE : null
  });
  spelled = [];
}

// Forget the last recording. What follows is a new word.
function startReading() {
  reader.reset();
  builder.restart();
  builder.space();
  spelled = [];
  showText();
}

// --- Loading ---

async function withTimeout(load, release) {
  const controller = new AbortController();
  const loading = load(controller.signal);
  let timeout = null;

  // Something that arrives after the timeout is not used, so release it.
  loading.then(
    loaded => {
      if (controller.signal.aborted) {
        release?.(loaded);
      }
    },
    () => {}
  );

  try {
    return await Promise.race([
      loading,
      new Promise((resolve, reject) => {
        timeout = setTimeout(() => {
          controller.abort();
          reject(new Error("Loading timed out."));
        }, LOAD_TIMEOUT_MS);
      })
    ]);
  } finally {
    clearTimeout(timeout);
  }
}

// Run a download once and share it. A failed one can be tried again.
// The returned function resolves to true when it worked.
function once(load) {
  let loading = null;

  return () => loading ??= load().then(
    () => true,
    error => {
      console.error(error);
      loading = null;
      return false;
    }
  );
}

// For files that no button asks for again.
async function keepTrying(load) {
  for (const wait of [...RETRY_WAITS_MS, null]) {
    if (await load()) {
      return true;
    }
    if (wait !== null) {
      await new Promise(resolve => setTimeout(resolve, wait));
    }
  }
  return false;
}

async function download(name, signal) {
  const response = await fetch(asset(name), { signal });

  if (!response.ok) {
    throw new Error(`Could not load ${name} (HTTP ${response.status})`);
  }
  return response;
}

const loadLetters = once(async () => {
  letterModel = await withTimeout(
    async signal => (await download("models/asl-sequence.bin", signal)).arrayBuffer()
  );
  createReader();
  showControls();
});

const loadSamples = once(async () => {
  const points = (values, size, scale) => Array.from(
    { length: values.length / size },
    (_, index) => {
      const [x, y, z] = values.slice(index * size, (index + 1) * size);
      return size === 3 ? { x: x / scale, y: y / scale, z: z / scale } : { x: x / scale, y: y / scale };
    }
  );
  const stored = await withTimeout(
    async signal => (await download("samples/samples.json", signal)).json()
  );

  samples = stored.map(({ signed, aspect, frames }) => ({
    signed,
    aspect,
    frames: frames.map(([time, world, image]) => ({
      time,
      aspect,
      world: world ? points(world, 3, 1e5) : null,
      image: image ? points(image, 2, 1e4) : null
    }))
  }));
  showControls();
  if (source === null) {
    showPoster();
  }
});

const loadWords = once(async () => {
  const [words, confusions] = await withTimeout(signal => Promise.all([
    download("words/english.txt", signal).then(response => response.text()),
    download("words/confusions.json", signal).then(response => response.json())
  ]));

  suggester = createSuggester(words.trim().split(/\s+/), confusions);
  showSuggestions();
});

let loadingHands = null;

// The library and model that find hands, about 19 MB. Resolves to true when ready.
function loadHands() {
  loadingHands ??= withTimeout(loadHandRecognizer, loaded => loaded.close()).then(
    loaded => {
      recognizer = loaded;
      browserUnsupported = false;
      return true;
    },
    error => {
      console.error(error);
      loadingHands = null;
      browserUnsupported = error?.name === "NotSupportedError";
      return false;
    }
  );
  return loadingHands;
}

// Everything the camera needs. The small letter model comes first, because the
// samples only need that.
async function loadModel() {
  if (!reader) {
    setText(modelStatus, "Loading the letter model…");
  }
  const lettersReady = await loadLetters();

  if (lettersReady && !recognizer) {
    setText(modelStatus, "Letter model ready. Loading the hand finder for the camera…");
  }
  const ready = lettersReady && await loadHands();

  setText(modelStatus, ready
    ? "Ready"
    : browserUnsupported
      ? UNSUPPORTED_MESSAGE
      : "Loading failed. Start the camera to try again.");
  return ready;
}

// Drop a hand finder that failed, so the next frame loads a new one.
function discardHands() {
  try {
    recognizer?.close();
  } catch (error) {
    console.error(error);
  }
  recognizer = null;
  loadingHands = null;
}

// --- Camera ---

function captureFrame() {
  const scale = Math.min(1, 640 / Math.max(camera.videoWidth, camera.videoHeight));

  canvas.width = Math.max(1, Math.round(camera.videoWidth * scale));
  canvas.height = Math.max(1, Math.round(camera.videoHeight * scale));
  context.drawImage(camera, 0, 0, canvas.width, canvas.height);
}

async function recognizeFrame(session) {
  const isCurrent = () => session === generation && cameraStream;

  if (!isCurrent()) {
    return;
  }

  const started = performance.now();
  let delay = 0;

  try {
    if (!recognizer || !reader) {
      setText(recognitionStatus, "Loading the model…");

      const ready = await loadModel();

      if (!isCurrent()) {
        return;
      }
      if (!ready) {
        throw new Error("The model is not loaded.");
      }
      setText(errorMessage, "");
      startReading();
    }

    if (camera.videoWidth && camera.videoHeight && camera.readyState >= 2) {
      const time = performance.now();

      captureFrame();

      const result = await recognizer.recognize(canvas, { videoSession: session });

      // The camera may have stopped or restarted while this frame was processed.
      if (!isCurrent()) {
        return;
      }

      // Frames without a hand count too: letters and spaces can still follow them.
      readFrame({
        time, world: result.world, image: result.world && result.hands[0],
        aspect: canvas.width / canvas.height
      });
      setText(errorMessage, "");
      showHint(HINTS[result.status] ?? HINTS.no_hand);
      draw(() => drawHands(handOverlay, result.hands, canvas.width, canvas.height));
    }
  } catch (error) {
    if (!isCurrent()) {
      return;
    }

    console.error(error);

    if (browserUnsupported) {
      // Trying again cannot help, so release the camera.
      stop();
      setText(modelStatus, UNSUPPORTED_MESSAGE);
      setText(errorMessage, UNSUPPORTED_MESSAGE);
      return;
    }

    const wasReady = recognizer !== null;

    discardHands();
    draw(() => drawHands(handOverlay, [], canvas.width, canvas.height));
    setText(recognitionStatus, "Trying again…");
    setText(errorMessage, wasReady
      ? "Reading stopped working. Loading the model again."
      : "The model could not be loaded. Check your connection. Trying again.");
    delay = RETRY_DELAY_MS;
  }

  frameTimer = setTimeout(
    () => recognizeFrame(session),
    delay || Math.max(MIN_PAUSE_MS, FRAME_INTERVAL_MS - (performance.now() - started))
  );
}

// Ends the camera or sample. The text stays.
function stop() {
  generation++;
  source = null;
  isStarting = false;
  hint = { text: "", since: 0 };

  clearTimeout(frameTimer);
  frameTimer = null;

  cameraStream?.getTracks().forEach(track => {
    track.onended = null;
    track.stop();
  });
  cameraStream = null;
  camera.srcObject = null;

  setText(cameraStatus, "Camera off");
  setText(recognitionStatus, "Start the camera, or play a sample");
  showPoster();
  showControls();
}

const CAMERA_ERRORS = {
  NotAllowedError: "Camera access was denied. Allow it in the browser's site settings, then start again.",
  NotFoundError: "No camera was found. Connect one, or play a sample.",
  NotReadableError: "Another app is using the camera. Close it, then start again.",
  OverconstrainedError: "The camera does not support the size this page asks for.",
  SecurityError: "The browser's security settings block the camera."
};

async function startCamera() {
  if (source === "camera" || isStarting) {
    return;
  }

  stop();
  isStarting = true;

  const session = generation;

  showControls();
  setText(errorMessage, "");
  setText(cameraStatus, "Starting camera");
  setText(recognitionStatus, "Waiting for camera access");

  try {
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error("Camera API unavailable");
    }

    const stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } },
      audio: false
    });

    if (session !== generation) {
      stream.getTracks().forEach(track => track.stop());
      return;
    }

    cameraStream = stream;
    camera.srcObject = stream;
    stream.getVideoTracks().forEach(track => {
      track.onended = () => {
        if (session === generation) {
          stop();
          setText(errorMessage, "The camera was disconnected. Start it again.");
        }
      };
    });

    await camera.play();

    if (session !== generation) {
      return;
    }

    source = "camera";
    setText(cameraStatus, "Camera on");
    draw(() => drawHands(handOverlay, [], 4, 3));
    if (reader) {
      startReading();
    }
    recognizeFrame(session);
  } catch (error) {
    if (session !== generation) {
      return;
    }

    stop();
    setText(cameraStatus, "Camera error");
    setText(errorMessage, CAMERA_ERRORS[error.name] ||
      "The camera could not be started. Use https or localhost, and check its permission.");
  } finally {
    // After Stop, a newer start may already be waiting for permission.
    if (session === generation) {
      isStarting = false;
      showControls();
    }
  }
}

// --- Samples ---

// Plays recorded hand points at their original speed through the same model.
function playSample() {
  if (!reader || !samples) {
    return;
  }

  stop();

  const session = generation;
  const sample = samples[Number(sampleChoice.value)] ?? samples[0];
  const last = sample.frames.at(-1).time;
  const frames = [
    ...sample.frames,
    ...Array.from({ length: SAMPLE_TAIL_FRAMES }, (_, index) => ({
      time: last + FRAME_INTERVAL_MS * (index + 1), world: null, image: null, aspect: sample.aspect
    }))
  ];
  const started = performance.now() - frames[0].time;

  source = "sample";
  setText(errorMessage, "");
  setText(cameraStatus, "Playing sample");
  setText(recognitionStatus, HINTS.hand);
  startReading();
  showControls();
  stopButton.focus({ preventScroll: true });

  function next(at) {
    if (session !== generation) {
      return;
    }
    if (at === frames.length) {
      const hadFocus = document.activeElement === stopButton;

      stop();
      if (hadFocus) {
        sampleButton.focus({ preventScroll: true });
      }
      setText(recognitionStatus, `Sample finished. The person signed ${sample.signed.toUpperCase()}`);
      return;
    }

    readFrame(frames[at]);
    draw(() => showSampleHand(sample, frames[at]));
    frameTimer = setTimeout(
      () => next(at + 1),
      at + 1 < frames.length ? Math.max(0, started + frames[at + 1].time - performance.now()) : 0
    );
  }

  next(0);
}

// --- Controls ---

startButton.addEventListener("click", startCamera);
sampleButton.addEventListener("click", playSample);

stopButton.addEventListener("click", () => {
  stop();
  setText(errorMessage, "");
});

// A change by hand, as opposed to one that was read.
function edited(changed, message) {
  if (changed) {
    spelled = [];
    offered = null;
    holdSuggestionsUntil = 0;
    setText(transcriptStatus, message);
    showText();
  }
}

// A button that turned itself off loses the keyboard focus, so pass it on.
function keepFocus(button, other) {
  if (button.disabled && (document.activeElement === button || document.activeElement === document.body)) {
    (other.disabled ? transcript : other).focus({ preventScroll: true });
  }
}

undoButton.addEventListener("click", () => {
  edited(builder.undo(), "Last change undone");
  keepFocus(undoButton, startButton);
});
addSpaceButton.addEventListener("click", () => {
  edited(builder.space(), "Space added");
  keepFocus(addSpaceButton, undoButton);
});
clearTextButton.addEventListener("click", () => {
  edited(builder.clear(), "Text cleared. Undo brings it back.");
  keepFocus(clearTextButton, undoButton);
});
transcript.addEventListener("input", () => edited(builder.edit(transcript.value), ""));

suggestionButtons.forEach(button => {
  button.addEventListener("click", () => {
    const word = button.textContent;

    if (!offered) {
      return;
    }
    // Move on first: these buttons are about to change or disappear.
    setDisabled(undoButton, false);
    undoButton.focus({ preventScroll: true });
    edited(builder.choose(word, offered), `Changed ${offered.word} to ${word}`);
  });
});
for (const event of ["pointerenter", "pointermove"]) {
  suggestionBox.addEventListener(event, () => {
    holdSuggestionsUntil = performance.now() + HOLD_SUGGESTIONS_MS;
  });
}
suggestionBox.addEventListener("pointerleave", () => {
  holdSuggestionsUntil = 0;
  showSuggestions();
});

characterChoices.forEach(choice => choice.addEventListener("change", () => {
  if (letterModel) {
    createReader();
  }
}));

window.addEventListener("pagehide", stop);
window.addEventListener("resize", () => {
  samples?.forEach(sample => { delete sample.area; });
  if (source === null) {
    showPoster();
  }
});

showControls();
showText();

// The samples and the letter model come first. The large hand finder waits for them,
// and for the camera button when the visitor asked to save data.
(async () => {
  keepTrying(loadSamples).then(worked => {
    if (!worked) {
      setText(sampleCredit, "The samples could not be loaded. Reload the page to try again.");
    }
  });

  const letters = loadLetters();

  letters.then(() => keepTrying(loadWords)).then(worked => {
    if (!worked) {
      setText(noSuggestions, "Suggestions could not be loaded. Reload the page to try again.");
    }
  });

  if (navigator.connection?.saveData) {
    setText(modelStatus, await letters
      ? "Letter model ready. Starting the camera downloads 19 MB more."
      : "Loading failed. Start the camera to try again.");
  } else {
    loadModel();
  }
})();
