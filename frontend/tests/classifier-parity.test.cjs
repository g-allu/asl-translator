// The JavaScript classifier must agree with the Python model it was exported from.
// ASL_PARITY_FIXTURE can point to a full fixture written by
// "python -m ml.export_browser_model --full-fixture PATH". ASL_PARITY_REPORT
// saves a summary of the comparison.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

const classifierModule = require("../../ml/browser/letter-classifier.js");
const { RETRY_PADDING, RETRY_TINT } = require("../hand-recognizer.js");

const fixturePath = process.env.ASL_PARITY_FIXTURE ||
  path.join(__dirname, "fixtures/classifier-parity.json");
const fixture = JSON.parse(fs.readFileSync(fixturePath, "utf8"));

const modelBytes = fs.readFileSync(path.join(__dirname, "../../ml/browser/asl-alphabet.bin"));
const modelBuffer = modelBytes.buffer.slice(
  modelBytes.byteOffset,
  modelBytes.byteOffset + modelBytes.byteLength
);

const MAX_PROBABILITY_ERROR = 1e-3;

function largestDifference(actual, expected) {
  assert.equal(actual.length, expected.length);
  return expected.reduce(
    (largest, value, index) => Math.max(largest, Math.abs(value - actual[index])),
    0
  );
}

test("Exported model lists the letters and threshold used by Python", () => {
  const classifier = classifierModule.createClassifier(modelBuffer);

  assert.deepEqual(classifier.letters, fixture.letters);
  assert.equal(classifier.threshold, fixture.threshold);
  // The page's hand finder must retry the way the classifier's training data was made.
  assert.equal(classifier.retryPadding, RETRY_PADDING);
  assert.deepEqual(classifier.retryTint, RETRY_TINT);
});

test("Landmark normalization matches Python", () => {
  for (const { points, landmarks } of fixture.normalization) {
    const objects = points.map(([x, y, z]) => ({ x, y, z }));
    const actual = classifierModule.normalizeLandmarks(objects);

    assert.ok(largestDifference(actual, landmarks) < 1e-6);
  }
});

test("Hand-shape features match Python", () => {
  for (const { landmarks, values } of fixture.features) {
    const actual = classifierModule.modelFeatures(landmarks);

    assert.ok(largestDifference(actual, values) < 1e-5);
  }
});

test("Every sample gets the same letter, decision, and probabilities as Python", context => {
  const classifier = classifierModule.createClassifier(modelBuffer);
  let worst = 0;

  assert.ok(fixture.samples.length > 0);

  for (const sample of fixture.samples) {
    const actual = classifier.classify(sample.landmarks);
    const expectedScore = Math.max(...sample.probabilities);

    worst = Math.max(worst, largestDifference(actual.probabilities, sample.probabilities));

    assert.equal(actual.letter, sample.letter, `row ${sample.row}`);
    assert.equal(
      actual.candidate,
      fixture.letters[sample.probabilities.indexOf(expectedScore)],
      `row ${sample.row}`
    );
    assert.ok(Math.abs(actual.confidence - expectedScore) <= MAX_PROBABILITY_ERROR);
  }

  context.diagnostic(
    `${fixture.samples.length} samples, largest probability difference ${worst.toExponential(2)}`
  );

  if (process.env.ASL_PARITY_REPORT) {
    fs.writeFileSync(process.env.ASL_PARITY_REPORT, `${JSON.stringify({
      samples: fixture.samples.length,
      testSplitDetectedHands: fixture.testSplitDetectedHands,
      sameLetterAndDecision: fixture.samples.length,
      largestProbabilityDifference: worst,
      allowedProbabilityDifference: MAX_PROBABILITY_ERROR
    }, null, 2)}\n`);
  }

  assert.ok(worst <= MAX_PROBABILITY_ERROR, `largest probability difference was ${worst}`);
});

test("Committed fixture covers accepted and rejected samples for every letter", () => {
  const labels = new Set(fixture.samples.map(sample => sample.label));

  assert.deepEqual([...labels].sort(), fixture.letters);
  assert.ok(fixture.samples.some(sample => sample.letter === null));
  assert.ok(fixture.samples.some(sample => sample.letter !== null));
});

test("Unusable landmarks are rejected", () => {
  const point = { x: 0.1, y: 0.2, z: 0.3 };

  assert.equal(classifierModule.normalizeLandmarks([point]), null);
  assert.equal(classifierModule.normalizeLandmarks(Array(21).fill(point)), null);
  assert.equal(
    classifierModule.normalizeLandmarks([
      ...Array.from({ length: 20 }, (_, index) => ({ x: index, y: 1, z: 1 })),
      { x: NaN, y: 0, z: 0 }
    ]),
    null
  );
});

test("Damaged or incompatible model files are refused", () => {
  const corrupted = modelBuffer.slice(0);
  new Uint8Array(corrupted)[0] = 0;

  assert.throws(() => classifierModule.createClassifier(corrupted), /not an ASL model/);
  assert.throws(
    () => classifierModule.createClassifier(modelBuffer.slice(0, modelBuffer.byteLength - 4)),
    /incomplete/
  );

  // Same-length edit, so only the version check can reject it.
  const text = Buffer.from(modelBuffer.slice(0));
  const at = text.indexOf("orientation-v2");
  text[at + "orientation-v".length] = "9".charCodeAt(0);
  assert.throws(
    () => classifierModule.createClassifier(
      text.buffer.slice(text.byteOffset, text.byteOffset + text.byteLength)
    ),
    /different feature version/
  );
});
