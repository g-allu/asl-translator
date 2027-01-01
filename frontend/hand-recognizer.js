// Find one hand with MediaPipe and name its letter, all inside the browser.
// Follows HandExtractor and predict_image in ml/asl_model.py.
(function (root) {
  "use strict";

  const { normalizeLandmarks, createClassifier } =
    typeof module !== "undefined" && module.exports
      ? require("./asl-classifier.js")
      : root.AslClassifier;

  // Python rounds halves to the nearest even number.
  function roundHalfEven(value) {
    const floor = Math.floor(value);
    return value - floor === 0.5 ? floor + (floor % 2) : Math.round(value);
  }

  // Turn RGBA pixels gray, then map dark to light onto a range of skin tones.
  // The palm detector misses many hands whose color is unusual for skin, for
  // example next to a strongly colored background. Matches tint_like_skin in
  // ml/asl_model.py, including Pillow's integer luma.
  function tintLikeSkin(pixels, [dark, light]) {
    for (let at = 0; at < pixels.length; at += 4) {
      const gray = (
        pixels[at] * 19595 + pixels[at + 1] * 38470 + pixels[at + 2] * 7471 + 32768
      ) >> 16;

      for (let channel = 0; channel < 3; channel++) {
        pixels[at + channel] =
          dark[channel] + Math.floor((light[channel] - dark[channel]) * gray / 255);
      }
    }
  }

  function createRecognizer({ landmarker, classifier, createCanvas }) {
    if (!classifier.retryTint) {
      landmarker.close();
      throw new Error("The classifier and hand recognizer are different versions.");
    }

    const padded = createCanvas();
    const paddedContext = padded.getContext("2d");

    // The palm detector often misses hands that fill the frame. A black border
    // makes the hand smaller relative to the image and recovers many of them.
    function detectPadded(frame, tinted) {
      const border = Math.max(
        1,
        roundHalfEven(Math.max(frame.width, frame.height) * classifier.retryPadding)
      );

      padded.width = frame.width + 2 * border;
      padded.height = frame.height + 2 * border;
      paddedContext.fillStyle = "#000";
      paddedContext.fillRect(0, 0, padded.width, padded.height);
      paddedContext.drawImage(frame, border, border);

      if (tinted) {
        const image = paddedContext.getImageData(border, border, frame.width, frame.height);
        tintLikeSkin(image.data, classifier.retryTint);
        paddedContext.putImageData(image, border, border);
      }

      const result = landmarker.detect(padded);

      return {
        worldLandmarks: result.worldLandmarks,
        landmarks: result.landmarks.map(points => points.map(({ x, y }) => ({
          x: (x * padded.width - border) / frame.width,
          y: (y * padded.height - border) / frame.height
        })))
      };
    }

    // Live video allows one retry per frame, so a missed hand costs the same as
    // before the tinted retry existed. Keep the retry that works and switch to
    // the other one when it finds nothing. Every camera session starts again
    // with the padded retry.
    let currentSession = null;
    let liveRetryTinted = false;

    function detectWithRetries(frame, videoSession) {
      const live = videoSession !== null;

      if (live && videoSession !== currentSession) {
        currentSession = videoSession;
        liveRetryTinted = false;
      }

      let detection = landmarker.detect(frame);

      for (const tinted of live ? [liveRetryTinted] : [false, true]) {
        if (detection.worldLandmarks.length > 0) {
          return detection;
        }
        detection = detectPadded(frame, tinted);
      }

      if (live && detection.worldLandmarks.length === 0) {
        liveRetryTinted = !liveRetryTinted;
      }

      return detection;
    }

    // frame is a canvas. hands holds image positions from 0 to 1 for drawing.
    // world is the only visible hand in meters, for sequence-model.js, or null.
    // Without videoSession, every retry runs and the result depends only on the frame.
    function recognize(frame, { videoSession = null } = {}) {
      const detection = detectWithRetries(frame, videoSession);

      const hands = detection.landmarks.map(
        points => points.map(({ x, y }) => ({ x, y }))
      );
      const withoutLetter = status => ({
        status, letter: null, confidence: null, hands, world: null
      });

      if (detection.worldLandmarks.length === 0) {
        return withoutLetter("no_hand");
      }

      if (detection.worldLandmarks.length > 1) {
        return withoutLetter("multiple_hands");
      }

      const landmarks = normalizeLandmarks(detection.worldLandmarks[0]);

      if (!landmarks) {
        return withoutLetter("invalid_landmarks");
      }

      const { letter, confidence } = classifier.classify(landmarks);

      return {
        status: letter ? "recognized" : "uncertain",
        letter,
        confidence,
        hands,
        world: detection.worldLandmarks[0]
      };
    }

    return {
      letters: classifier.letters,
      recognize,
      close: () => landmarker.close()
    };
  }

  async function download(url, signal) {
    const response = await fetch(url, { signal });

    if (!response.ok) {
      throw new Error(`Could not load ${url} (HTTP ${response.status})`);
    }

    return response.arrayBuffer();
  }

  // Every file is relative to this script, so the page works from any folder.
  async function loadHandRecognizer(base, signal) {
    const asset = name => new URL(name, base).href;

    // MediaPipe reads frames through WebGL even when the model runs on the CPU.
    // Check before downloading anything.
    if (!document.createElement("canvas").getContext("webgl2")) {
      const error = new Error("WebGL 2 is not available.");
      error.name = "NotSupportedError";
      throw error;
    }

    // The page's version number also keeps the letter model in step with this script.
    const version = new URL(base).search;

    const [vision, handModel, letterModel] = await Promise.all([
      import(asset("vendor/mediapipe/vision_bundle.mjs")),
      download(asset("vendor/mediapipe/hand_landmarker.task"), signal),
      download(asset(`models/asl-alphabet.bin${version}`), signal)
    ]);

    const classifier = createClassifier(letterModel);

    // The CPU delegate and these options match the Python pipeline.
    const landmarker = await vision.HandLandmarker.createFromOptions(
      {
        wasmLoaderPath: asset("vendor/mediapipe/vision_wasm_internal.js"),
        wasmBinaryPath: asset("vendor/mediapipe/vision_wasm_internal.wasm")
      },
      {
        baseOptions: {
          modelAssetBuffer: new Uint8Array(handModel),
          delegate: "CPU"
        },
        runningMode: "IMAGE",
        numHands: 2,
        minHandDetectionConfidence: 0.5,
        minHandPresenceConfidence: 0.5
      }
    );

    return createRecognizer({
      landmarker,
      classifier,
      createCanvas: () => document.createElement("canvas")
    });
  }

  if (typeof module !== "undefined" && module.exports) {
    module.exports = { createRecognizer, tintLikeSkin };
  } else {
    const base = document.currentScript.src;
    root.loadHandRecognizer = signal => loadHandRecognizer(base, signal);
  }
})(globalThis);
