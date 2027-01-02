// The JavaScript sequence model must agree with the Python model it was exported from.
// ASL_SEQUENCE_CLIPS can point to real clips written by
// "python -m ml.evaluate_sequence browser-clips --output PATH". ASL_SEQUENCE_REPORT
// saves a summary of that comparison.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

const { createInputBuilder, createSequenceReader } = require("../sequence-model.js");

const fixture = JSON.parse(
  fs.readFileSync(path.join(__dirname, "fixtures/sequence-parity.json"), "utf8")
);
const bytes = fs.readFileSync(path.join(__dirname, "../models/asl-sequence.bin"));
const buffer = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);

const readFrames = ({ frames, aspect }) => frames.map(({ time, world, image }) => ({
  time,
  aspect,
  world: world && world.map(([x, y, z]) => ({ x, y, z })),
  image: image && image.map(([x, y]) => ({ x, y }))
}));
const frames = readFrames(fixture);

const largestDifference = (actual, expected) => {
  assert.equal(actual.length, expected.length);
  return expected.reduce(
    (largest, value, index) => Math.max(largest, Math.abs(value - actual[index])), 0
  );
};

// Python's choice per frame, written out as characters.
function expectedCharacters(characters) {
  let previous = 0;
  return fixture.logProbabilities.map(row => {
    const best = row.indexOf(Math.max(...row));
    const added = best !== 0 && best !== previous ? characters[best - 1] : null;
    previous = best;
    return added;
  });
}

test("Shape, movement, gap, and timing inputs match Python", () => {
  const build = createInputBuilder();

  frames.forEach((frame, index) => {
    const difference = largestDifference(build(frame), fixture.inputs[index]);
    assert.ok(difference < 1e-3, `frame ${index}: ${difference}`);
  });
});

test("Every frame gets the same probabilities and characters as Python", context => {
  const reader = createSequenceReader(buffer);
  const expected = expectedCharacters(reader.characters);
  let worst = 0;

  frames.forEach((frame, index) => {
    const { added, logProbabilities } = reader.push(frame);
    const probabilities = Array.from(logProbabilities, Math.exp);

    worst = Math.max(worst, largestDifference(
      probabilities, fixture.logProbabilities[index].map(Math.exp)
    ));
    assert.equal(added, expected[index], `frame ${index}`);
  });

  context.diagnostic(`largest probability difference ${worst.toExponential(2)}`);
  assert.ok(worst < 1e-3);
});

test("Reset forgets everything that was signed before", () => {
  const reader = createSequenceReader(buffer);
  const first = frames.map(frame => reader.push(frame).logProbabilities);

  reader.reset();
  frames.forEach((frame, index) => {
    assert.deepEqual(reader.push(frame).logProbabilities, first[index]);
  });
});

test("Only allowed characters appear", () => {
  const reader = createSequenceReader(buffer, { allowed: "xyz" });
  const added = frames.map(frame => reader.push(frame).added).filter(Boolean);

  assert.ok(added.every(character => "xyz".includes(character)));
});

test("No hand from the start gives no characters", () => {
  const reader = createSequenceReader(buffer);

  for (let index = 0; index < 150; index++) {
    const { added } = reader.push({ time: index * 67, world: null, image: null, aspect: 1 });
    assert.equal(added, null, `frame ${index}`);
  }
});

test("Damaged or incompatible model files are refused", () => {
  const corrupted = buffer.slice(0);
  new Uint8Array(corrupted)[0] = 0;

  assert.throws(() => createSequenceReader(corrupted), /not an ASL sequence model/);
  assert.throws(() => createSequenceReader(buffer.slice(0, buffer.byteLength - 4)), /incomplete/);

  const text = Buffer.from(buffer.slice(0));
  const at = text.indexOf("motion-gap-v1");
  text[at + "motion-gap-v".length] = "9".charCodeAt(0);
  assert.throws(
    () => createSequenceReader(text.buffer.slice(text.byteOffset, text.byteOffset + text.byteLength)),
    /different feature version/
  );
});

test("Real clips give the text that Python scored", {
  skip: !process.env.ASL_SEQUENCE_CLIPS && "needs the dataset"
}, context => {
  const clips = JSON.parse(fs.readFileSync(process.env.ASL_SEQUENCE_CLIPS, "utf8"));
  const reader = createSequenceReader(buffer);
  const times = [];
  let same = 0;

  for (const clip of clips) {
    reader.reset();
    let text = "";

    for (const frame of readFrames(clip)) {
      const start = performance.now();
      text += reader.push(frame).added ?? "";
      times.push(performance.now() - start);
    }
    same += text === clip.text;
  }

  times.sort((a, b) => a - b);
  const report = {
    clips: clips.length,
    frames: times.length,
    sameText: same,
    millisecondsPerFrame: {
      median: Number(times[Math.floor(times.length / 2)].toFixed(2)),
      p95: Number(times[Math.floor(times.length * 0.95)].toFixed(2))
    }
  };

  context.diagnostic(JSON.stringify(report));
  if (process.env.ASL_SEQUENCE_REPORT) {
    fs.writeFileSync(process.env.ASL_SEQUENCE_REPORT, `${JSON.stringify(report, null, 2)}\n`);
  }
  // Half-precision storage in Python may flip a rare tie.
  assert.ok(same >= clips.length * 0.98, `${same} of ${clips.length} clips`);
});
