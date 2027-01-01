// Exercise detection, the padded retry, and result mapping with fake MediaPipe output.
const assert = require("node:assert/strict");
const test = require("node:test");

const { createRecognizer } = require("../hand-recognizer.js");
const { drawHands } = require("../hand-overlay.js");

// A usable hand: 21 distinct points, already scaled like image coordinates.
const hand = Array.from({ length: 21 }, (_, index) => ({
  x: 0.4 + index / 200, y: 0.5 + (index % 5) / 50, z: index / 300
}));
const found = (...hands) => ({ landmarks: hands, worldLandmarks: hands });
const nothing = found();

function setup(results, { letter = "A", confidence = 0.9 } = {}) {
  const detected = [];
  const drawn = [];
  const classified = [];
  let closed = 0;

  const recognizer = createRecognizer({
    landmarker: {
      detect(canvas) {
        detected.push([canvas.width, canvas.height]);
        return results[detected.length - 1];
      },
      close() { closed++; }
    },
    classifier: {
      letters: ["A", "B"],
      retryPadding: 0.5,
      classify(landmarks) {
        classified.push(landmarks);
        return { letter, confidence };
      }
    },
    createCanvas: () => ({
      width: 0,
      height: 0,
      getContext() {
        return {
          set fillStyle(color) { drawn.push(["color", color]); },
          fillRect: (...area) => drawn.push(["fill", ...area]),
          drawImage: (source, ...position) => drawn.push(["image", ...position])
        };
      }
    })
  });

  return { recognizer, detected, drawn, classified, closed: () => closed };
}

const frame = { width: 640, height: 480 };

test("One hand is classified without a retry", () => {
  const { recognizer, detected, classified } = setup([found(hand)]);
  const result = recognizer.recognize(frame);

  assert.equal(result.status, "recognized");
  assert.equal(result.letter, "A");
  assert.equal(result.confidence, 0.9);
  assert.deepEqual(result.hands, [hand.map(({ x, y }) => ({ x, y }))]);
  assert.equal(detected.length, 1);
  assert.equal(classified[0].length, 63);
});

test("A missed hand is retried once on a copy with a black border", () => {
  const { recognizer, detected, drawn } = setup([nothing, found(hand)]);
  const result = recognizer.recognize(frame);

  // Half of the longer side is added on every edge.
  assert.deepEqual(detected, [[640, 480], [1280, 1120]]);
  assert.deepEqual(drawn, [
    ["color", "#000"], ["fill", 0, 0, 1280, 1120], ["image", 320, 320]
  ]);
  assert.equal(result.status, "recognized");
});

test("Landmarks from the padded copy are mapped back to the original frame", () => {
  const { recognizer } = setup([nothing, found(hand)]);
  const [point] = recognizer.recognize(frame).hands[0];

  assert.ok(Math.abs(point.x - (0.4 * 1280 - 320) / 640) < 1e-9);
  assert.ok(Math.abs(point.y - (0.5 * 1120 - 320) / 480) < 1e-9);
});

test("The border is rounded like Python for odd sizes", () => {
  const { recognizer, detected } = setup([nothing, nothing, nothing, nothing]);

  // round(2.5) is 2 and round(3.5) is 4 in Python.
  recognizer.recognize({ width: 5, height: 1 });
  recognizer.recognize({ width: 7, height: 1 });

  assert.deepEqual(detected[1], [9, 5]);
  assert.deepEqual(detected[3], [15, 9]);
});

test("No hand, several hands, and broken landmarks are reported", () => {
  const empty = { letter: null, confidence: null };
  const same = Array(21).fill({ x: 0.5, y: 0.5, z: 0 });

  assert.deepEqual(
    setup([nothing, nothing]).recognizer.recognize(frame),
    { status: "no_hand", ...empty, hands: [] }
  );

  const several = setup([found(hand, hand)]);
  const result = several.recognizer.recognize(frame);
  assert.equal(result.status, "multiple_hands");
  assert.equal(result.hands.length, 2);
  assert.equal(several.detected.length, 1);
  assert.equal(several.classified.length, 0);

  assert.equal(
    setup([found(same)]).recognizer.recognize(frame).status,
    "invalid_landmarks"
  );
});

test("A low score is uncertain and keeps its confidence", () => {
  const { recognizer } = setup([found(hand)], { letter: null, confidence: 0.4 });
  const result = recognizer.recognize(frame);

  assert.equal(result.status, "uncertain");
  assert.equal(result.letter, null);
  assert.equal(result.confidence, 0.4);
});

test("Letters come from the model and close releases MediaPipe", () => {
  const { recognizer, closed } = setup([]);

  assert.deepEqual(recognizer.letters, ["A", "B"]);
  recognizer.close();
  assert.equal(closed(), 1);
});

test("The skeleton is drawn in frame pixels and cleared when no hand is found", () => {
  const calls = [];
  const context = new Proxy({}, {
    get: (_, name) => (...values) => calls.push([name, ...values]),
    set: () => true
  });
  const overlay = { width: 0, height: 0, getContext: () => context };

  drawHands(overlay, [hand], 640, 480);
  assert.deepEqual([overlay.width, overlay.height], [640, 480]);
  assert.equal(calls.filter(([name]) => name === "arc").length, 21);
  const [, x, y] = calls.find(([name]) => name === "arc");
  assert.deepEqual([x, y], [0.4 * 640, 0.5 * 480]);

  calls.length = 0;
  drawHands(overlay, [], 640, 480);
  assert.deepEqual(calls, [["clearRect", 0, 0, 640, 480]]);
});
