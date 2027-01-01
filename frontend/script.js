
const camera = document.getElementById("camera");
const startButton = document.getElementById("startCamera");
const stopButton = document.getElementById("stopCamera");
const cameraStatus = document.getElementById("cameraStatus");
const cameraPlaceholder = document.getElementById("cameraPlaceholder");
const errorMessage = document.getElementById("errorMessage");
const modelStatus = document.getElementById("modelStatus");
const detectedLetter = document.getElementById("detectedLetter");
const recognitionStatus = document.getElementById("recognitionStatus");
const confidenceText = document.getElementById("confidenceText");
const transcriptDisplay = document.getElementById("transcript");
const transcriptStatus = document.getElementById("transcriptStatus");

const addLetterButton = document.getElementById("addLetter");
const addSpaceButton = document.getElementById("addSpace");
const deleteLastButton = document.getElementById("deleteLast");
const clearTextButton = document.getElementById("clearText");
const resetSessionButton = document.getElementById("resetSession");

const handOverlay = document.getElementById("handOverlay");

const canvas = document.createElement("canvas");
const context = canvas.getContext("2d");

const ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ".split("");

// J and Z are signed with motion, so the single-frame model leaves them out.
// The loaded model replaces this list when it supports more letters.
const DEFAULT_LETTERS = ALPHABET.filter(
  letter => letter !== "J" && letter !== "Z"
);

let supportedLetters = new Set(DEFAULT_LETTERS);

const VOTE_WINDOW_MS = 800;
const HOLD_MS = 600;
const MIN_SHARE = 0.6;
const MIN_FRAMES = 3;

// Recognition runs on the main thread, so leave time between frames for the page.
const FRAME_INTERVAL_MS = 66;
const MIN_PAUSE_MS = 15;
const RETRY_DELAY_MS = 2000;

// The first visit downloads about 21 MB, so allow for slow connections.
const LOAD_TIMEOUT_MS = 180000;

const UNSUPPORTED_MESSAGE =
  "This browser cannot run recognition because WebGL is off. " +
  "Turn on graphics acceleration or use another browser.";

let recentVotes = [];
let lastSeenAt = 0;

function lettersSummary(letters) {
  const sorted = [...letters].sort();
  const missing = ALPHABET.filter(letter => !letters.has(letter));

  if (missing.length === 0) {
    return "all 26 letters";
  }

  if (sorted.length <= 8) {
    return sorted.join(", ");
  }

  return `${sorted.length} letters (all except ${missing.join(" and ")})`;
}

function modelReadyText() {
  return `Model ready: ${lettersSummary(supportedLetters)}`;
}

function validLetters(list) {
  if (!Array.isArray(list)) {
    return null;
  }

  const letters = new Set(
    list.filter(
      letter => typeof letter === "string" && /^[A-Z]$/.test(letter)
    )
  );

  return letters.size > 0 ? letters : null;
}

let cameraStream = null;
let isStarting = false;
let transcript = "";
let currentLetter = "";
let generation = 0;
let recognitionTimer = null;
let recognizer = null;
let modelLoading = null;
let browserUnsupported = false;

// Update visible text only when its value changes.
function setText(element, value) {
  if (element.textContent !== value) {
    element.textContent = value;
  }
}

function setDisabled(element, disabled) {
  if (element.disabled !== disabled) {
    element.disabled = disabled;
  }
}

function updateTranscript() {
  setText(
    transcriptDisplay,
    transcript || "No translation yet"
  );

  setDisabled(addLetterButton, !currentLetter);

  setDisabled(
    addSpaceButton,
    !transcript || transcript.endsWith(" ")
  );

  setDisabled(deleteLastButton, !transcript);
  setDisabled(clearTextButton, !transcript);
}

function updateCameraButtons() {
  setDisabled(
    startButton,
    isStarting || cameraStream !== null
  );

  setDisabled(
    stopButton,
    !isStarting && cameraStream === null
  );
}

function resetRecognition(message = "Waiting for camera") {
  currentLetter = "";
  recentVotes = [];
  lastSeenAt = 0;

  setText(detectedLetter, "—");
  setText(confidenceText, "Recognition confidence: —");
  setText(recognitionStatus, message);

  updateTranscript();
}

// Pick the letter to show from the last VOTE_WINDOW_MS of results instead
// of reacting to every frame. One blurry or uncertain frame no longer blanks or
// flips the letter. The window is measured in time, so it works at any frame
// rate; the standalone webcam uses the same rule (StablePrediction in
// ml/asl_model.py).
function updateVotes(letter, confidence, now) {
  recentVotes.push({ time: now, letter, confidence });

  while (recentVotes[0].time <= now - VOTE_WINDOW_MS) {
    recentVotes.shift();
  }

  const weights = new Map();
  const counts = new Map();

  for (const vote of recentVotes) {
    if (vote.letter) {
      weights.set(vote.letter, (weights.get(vote.letter) || 0) + vote.confidence);
      counts.set(vote.letter, (counts.get(vote.letter) || 0) + 1);
    }
  }

  let leader = "";
  let total = 0;

  for (const [candidate, weight] of weights) {
    total += weight;

    if (!leader || weight > weights.get(leader)) {
      leader = candidate;
    }
  }

  // A letter locks in once the window is half full and the letter leads the
  // confidence-weighted vote and appears in at least half of the frames.
  const locked =
    leader !== "" &&
    now - recentVotes[0].time >= VOTE_WINDOW_MS / 2 &&
    weights.get(leader) / Math.max(total, 1e-9) >= MIN_SHARE &&
    counts.get(leader) >= Math.max(MIN_FRAMES, recentVotes.length / 2);

  if (locked && leader !== currentLetter) {
    currentLetter = leader;
    lastSeenAt = now;
  } else if (currentLetter && letter === currentLetter) {
    // The grace period counts from the last frame that showed the letter.
    lastSeenAt = now;
  }

  if (currentLetter && now - lastSeenAt > HOLD_MS) {
    currentLetter = "";
  }
}

function displayRecognitionResult(result, now = performance.now()) {
  const messages = {
    no_hand: "Show one hand to the camera",
    multiple_hands: "Please show only one hand",
    invalid_landmarks: "Hand unclear. Adjust your position",
    uncertain: "Sign uncertain. Hold the sign clearly and steady"
  };

  const validConfidence =
    typeof result?.confidence === "number" &&
    Number.isFinite(result.confidence) &&
    result.confidence >= 0 &&
    result.confidence <= 1;

  const isVote =
    result?.status === "recognized" &&
    supportedLetters.has(result?.letter) &&
    validConfidence;

  // Known non-letter outcomes and unsupported letters count as empty votes,
  // so a letter already shown survives them for up to HOLD_MS.
  const isEmptyVote =
    !isVote &&
    (Object.hasOwn(messages, result?.status ?? "") ||
      (result?.status === "recognized" &&
        typeof result?.letter === "string" &&
        validConfidence));

  if (!isVote && !isEmptyVote) {
    resetRecognition("No valid letter detected");
    return;
  }

  updateVotes(
    isVote ? result.letter : "",
    isVote ? result.confidence : 0,
    now
  );

  setText(detectedLetter, currentLetter || "—");

  setText(
    confidenceText,
    isVote
      ? `Recognition confidence: ${Math.round(result.confidence * 100)}%`
      : "Recognition confidence: —"
  );

  let status = "Hold the sign steady";

  if (!isVote) {
    status = messages[result.status] || "No valid letter detected";
  } else if (currentLetter) {
    status = "Letter ready. Click Add Letter";
  }

  setText(recognitionStatus, status);

  updateTranscript();
}

async function loadWithTimeout() {
  const controller = new AbortController();
  const loading = loadHandRecognizer(controller.signal);
  let timeout = null;

  // A recognizer that arrives after the timeout is not used, so release it.
  loading.then(
    loaded => {
      if (controller.signal.aborted) {
        loaded.close();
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
          reject(new Error("Loading the recognition model timed out."));
        }, LOAD_TIMEOUT_MS);
      })
    ]);
  } finally {
    clearTimeout(timeout);
  }
}

// Load the model once and share it. A failed load can be tried again.
// Resolves to true when the recognizer is ready.
function loadModel() {
  if (!modelLoading) {
    setText(modelStatus, "Loading recognition model…");

    modelLoading = loadWithTimeout().then(
      loaded => {
        recognizer = loaded;
        browserUnsupported = false;
        supportedLetters = validLetters(loaded.letters) || supportedLetters;
        setText(modelStatus, modelReadyText());
        return true;
      },
      error => {
        console.error(error);
        modelLoading = null;
        browserUnsupported = error?.name === "NotSupportedError";
        setText(
          modelStatus,
          browserUnsupported
            ? UNSUPPORTED_MESSAGE
            : "Model could not be loaded. Start the camera to retry."
        );
        return false;
      }
    );
  }

  return modelLoading;
}

// Drop a recognizer that failed so the next frame loads a fresh one.
function discardModel() {
  try {
    recognizer?.close();
  } catch (error) {
    console.error(error);
  }

  recognizer = null;
  modelLoading = null;
}

function showHands(hands) {
  // The skeleton is optional, so a drawing problem must not stop recognition.
  try {
    drawHands(handOverlay, hands, canvas.width, canvas.height);
  } catch (error) {
    console.error(error);
  }
}

function captureFrame() {
  const scale = Math.min(
    1,
    640 / Math.max(camera.videoWidth, camera.videoHeight)
  );

  canvas.width = Math.max(
    1,
    Math.round(camera.videoWidth * scale)
  );

  canvas.height = Math.max(
    1,
    Math.round(camera.videoHeight * scale)
  );

  context.drawImage(
    camera,
    0,
    0,
    canvas.width,
    canvas.height
  );
}

async function recognizeFrame(session) {
  const isCurrent = () => session === generation && cameraStream;

  if (!isCurrent()) {
    return;
  }

  const started = performance.now();

  let delay = 0;

  try {
    if (!recognizer) {
      setText(recognitionStatus, "Loading recognition model…");

      const ready = await loadModel();

      if (!isCurrent()) {
        return;
      }

      if (!ready) {
        throw new Error("The recognition model is not loaded.");
      }

      setText(errorMessage, "");
      resetRecognition("Looking for a sign…");
    }

    if (
      camera.videoWidth &&
      camera.videoHeight &&
      camera.readyState >= 2
    ) {
      captureFrame();

      const result = await recognizer.recognize(canvas, { videoSession: session });

      // The camera may have stopped or restarted while this frame was processed.
      if (!isCurrent()) {
        return;
      }

      setText(errorMessage, "");
      showHands(result.hands);
      displayRecognitionResult(result);
    }
  } catch (error) {
    if (!isCurrent()) {
      return;
    }

    console.error(error);

    if (browserUnsupported) {
      // Trying again cannot help, so release the camera.
      stopCamera();
      setText(modelStatus, UNSUPPORTED_MESSAGE);
      setText(errorMessage, UNSUPPORTED_MESSAGE);
      return;
    }

    const wasReady = recognizer !== null;

    discardModel();
    showHands([]);
    resetRecognition("Recognition unavailable. Retrying…");

    setText(
      modelStatus,
      wasReady
        ? "Recognition stopped working. Reloading the model…"
        : "Model could not be loaded. Retrying…"
    );

    setText(
      errorMessage,
      wasReady
        ? "Recognition failed. Retrying…"
        : "Cannot load the recognition model. Check your connection. Retrying…"
    );

    delay = RETRY_DELAY_MS;
  }

  recognitionTimer = setTimeout(
    () => recognizeFrame(session),
    delay || Math.max(
      MIN_PAUSE_MS,
      FRAME_INTERVAL_MS - (performance.now() - started)
    )
  );
}

function stopCamera() {
  generation++;

  clearTimeout(recognitionTimer);
  recognitionTimer = null;

  if (cameraStream) {
    cameraStream.getTracks().forEach(track => {
      track.onended = null;
      track.stop();
    });

    cameraStream = null;
  }

  camera.srcObject = null;
  showHands([]);
  cameraPlaceholder.style.display = "block";

  setText(cameraStatus, "Camera Off");

  // Stopping also cancels any scheduled retry.
  if (!recognizer && !modelLoading && !browserUnsupported) {
    setText(modelStatus, "Model not loaded. Start the camera to retry.");
  }

  resetRecognition();

  setDisabled(startButton, isStarting);
  setDisabled(stopButton, true);
}

startButton.addEventListener("click", async () => {
  if (cameraStream || isStarting) {
    return;
  }

  isStarting = true;

  const session = ++generation;

  updateCameraButtons();

  setText(errorMessage, "");
  setText(cameraStatus, "Starting Camera…");

  resetRecognition("Waiting for camera access");

  try {
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error("Camera API unavailable");
    }

    const stream = await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode: "user",
        width: { ideal: 640 },
        height: { ideal: 480 }
      },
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
        if (session !== generation) {
          return;
        }

        stopCamera();

        setText(
          errorMessage,
          "Camera connection ended. Start the camera again."
        );
      };
    });

    await camera.play();

    if (session !== generation) {
      return;
    }

    cameraPlaceholder.style.display = "none";

    setText(cameraStatus, "Camera Active");

    resetRecognition("Looking for a sign…");

    recognizeFrame(session);
  } catch (error) {
    if (session !== generation) {
      return;
    }

    stopCamera();

    setText(cameraStatus, "Camera Error");

    const messages = {
      NotAllowedError:
        "Camera access denied. Allow access in browser settings.",

      NotFoundError:
        "No webcam was detected.",

      NotReadableError:
        "Your webcam is unavailable or being used by another app.",

      OverconstrainedError:
        "The camera does not support the requested settings.",

      SecurityError:
        "Camera access is blocked by browser security settings."
    };

    setText(
      errorMessage,
      messages[error.name] ||
        "Unable to start the camera. Use localhost or HTTPS and check permissions."
    );

    setText(recognitionStatus, "Camera unavailable");
  } finally {
    isStarting = false;
    updateCameraButtons();
  }
});

stopButton.addEventListener("click", () => {
  stopCamera();

  setText(errorMessage, "");

  setText(
    transcriptStatus,
    transcript
      ? "Camera stopped. Your transcript is preserved."
      : "Camera stopped. Start again to translate."
  );
});

addLetterButton.addEventListener("click", () => {
  if (!currentLetter) {
    return;
  }

  transcript += currentLetter;

  setText(
    transcriptStatus,
    `Added ${currentLetter} to transcript`
  );

  updateTranscript();
});

addSpaceButton.addEventListener("click", () => {
  if (!transcript || transcript.endsWith(" ")) {
    return;
  }

  transcript += " ";

  setText(transcriptStatus, "Space added");

  updateTranscript();
});

deleteLastButton.addEventListener("click", () => {
  if (!transcript) {
    return;
  }

  transcript = transcript.slice(0, -1);

  setText(
    transcriptStatus,
    "Last character deleted"
  );

  updateTranscript();
});

clearTextButton.addEventListener("click", () => {
  transcript = "";

  setText(transcriptStatus, "Transcript cleared");

  updateTranscript();
});

resetSessionButton.addEventListener("click", () => {
  stopCamera();

  transcript = "";

  setText(
    transcriptStatus,
    "Session reset. Start the camera to translate again."
  );

  setText(errorMessage, "");

  updateTranscript();
});

window.addEventListener("pagehide", stopCamera);

resetRecognition();

setText(cameraStatus, "Camera Off");

updateCameraButtons();
loadModel();
