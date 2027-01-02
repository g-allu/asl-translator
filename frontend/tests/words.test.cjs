// The word builder, the suggestions, and the sample clips through the real model.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

const { createSequenceReader } = require("../sequence-model.js");
const { createWordBuilder } = require("../word-builder.js");
const { createSuggester, LETTERS } = require("../word-suggestions.js");
const { drawSolidHand, handArea } = require("../hand-overlay.js");

const file = name => path.join(__dirname, "..", name);
const words = fs.readFileSync(file("words/english.txt"), "utf8").trim().split("\n");
const confusions = JSON.parse(fs.readFileSync(file("words/confusions.json"), "utf8"));
const samples = JSON.parse(fs.readFileSync(file("samples/samples.json"), "utf8"));
const { suggest } = createSuggester(words, confusions);

function write(builder, text, time = 0) {
  for (const character of text) {
    builder.push({ time, seen: true, added: character });
  }
}

test("Spaces are never doubled and never come first", () => {
  const builder = createWordBuilder();

  assert.equal(builder.space(), false);
  write(builder, "  a  b ");
  assert.equal(builder.text, "A B ");
  assert.equal(builder.space(), false);
  builder.push({ time: 5000, seen: false, added: null });
  assert.equal(builder.text, "A B ");
});

test("A pause gives one space, and undoing it does not bring it back", () => {
  const builder = createWordBuilder({ pauseMs: 1000 });

  write(builder, "ab");
  assert.equal(builder.push({ time: 999, seen: false, added: null }), false);
  assert.equal(builder.push({ time: 1000, seen: false, added: null }), true);
  assert.equal(builder.text, "AB ");
  builder.undo();
  builder.push({ time: 2000, seen: false, added: null });
  assert.equal(builder.text, "AB");
  builder.push({ time: 2100, seen: true, added: "c" });
  builder.push({ time: 3200, seen: false, added: null });
  assert.equal(builder.text, "ABC ");
});

test("A late letter after a pause starts the next word", () => {
  const builder = createWordBuilder();

  write(builder, "a");
  builder.push({ time: 1500, seen: false, added: "b" });
  assert.equal(builder.text, "A B");
});

test("Double letters are kept", () => {
  const builder = createWordBuilder();

  write(builder, "hello");
  assert.equal(builder.text, "HELLO");
});

test("Every change can be undone in order", () => {
  const builder = createWordBuilder();

  write(builder, "ab");
  builder.choose("ABLE", builder.lastWord());
  builder.edit("able to");
  builder.clear();
  for (const text of ["able to", "ABLE ", "AB", "A", ""]) {
    assert.equal(builder.undo(), true);
    assert.equal(builder.text, text);
  }
  assert.equal(builder.undo(), false);
  assert.equal(builder.canUndo, false);
});

test("A chosen word replaces only the word it was offered for", () => {
  const builder = createWordBuilder();

  write(builder, "to toxas");
  const offered = builder.lastWord();
  write(builder, " u");
  assert.equal(builder.choose("TEXAS", offered), true);
  assert.equal(builder.text, "TO TEXAS U");
  assert.equal(builder.choose("TEXAS", offered), false);
});

test("Suggestions use the model's known mistakes, and never repeat the typed word", () => {
  assert.ok(suggest("toxas").includes("texas"));
  assert.ok(suggest("califor", { unfinished: true }).includes("california"));
  assert.ok(!suggest("house").includes("house"));
  assert.ok(suggest("hous").length <= 3);
  for (const text of ["", "a", "12", "www.a", "x".repeat(40)]) {
    assert.deepEqual(suggest(text), []);
  }
});

test("A missed space is offered back, but not inside a known word", () => {
  assert.ok(suggest("newjersey").includes("new jersey"));
  assert.ok(suggest("together").every(word => !word.includes(" ")));
});

test("Skipping hopeless words gives the same answer as trying every word", () => {
  const few = words.filter((_, index) => index % 15 === 0);
  const fast = createSuggester(few, confusions);
  // Without a third word to beat, nothing is skipped.
  for (const typed of ["hapen", "goverment", "chuch", "sprins", "mont"]) {
    for (const unfinished of [false, true]) {
      const all = createSuggester(few, confusions, { worst: 1e9 })
        .suggest(typed, { count: few.length, unfinished });
      const shown = fast.suggest(typed, { unfinished });
      assert.deepEqual(shown, all.slice(0, shown.length), typed);
    }
  }
});

test("The word list and the confusions have the expected form", () => {
  assert.equal(words.length, 30000);
  assert.equal(new Set(words).size, words.length);
  assert.ok(words.every(word => /^[a-z]+$/.test(word)));
  assert.deepEqual(Object.keys(confusions), [...LETTERS, "extra"]);
  assert.ok(Object.values(confusions).every(row => row.length === 27));
});

test("The real model spells the sample clips from hand points", () => {
  const bytes = fs.readFileSync(file("models/asl-sequence.bin"));
  const reader = createSequenceReader(
    bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength),
    { allowed: `${LETTERS} ` }
  );
  const points = (values, size, scale) => Array.from({ length: 21 }, (_, index) => {
    const [x, y, z] = values.slice(index * size, (index + 1) * size).map(value => value / scale);
    return { x, y, z };
  });
  const read = samples.map(({ aspect, frames }) => {
    const builder = createWordBuilder();
    reader.reset();
    const last = frames.at(-1)[0];
    for (const [time, world, image] of [...frames, ...Array.from({ length: 15 }, (_, at) => [last + 66 * (at + 1)])]) {
      const { added } = reader.push({
        time, aspect, world: world ? points(world, 3, 1e5) : null, image: image ? points(image, 2, 1e4) : null
      });
      builder.push({ time, seen: Boolean(world), added });
    }
    return builder.text.trim();
  });

  assert.deepEqual(samples.map(({ signed }) => signed), ["omaha nebraska", "hampton virginia", "college station texas"]);
  assert.deepEqual(read, ["OMAHA NEBRASKA", "HAMPTON VIRGINIA", "COLLEGE STATION TOXAS"]);
});

test("Samples hold hand points only", () => {
  for (const sample of samples) {
    assert.deepEqual(Object.keys(sample).sort(), ["aspect", "frames", "signed"]);
    for (const frame of sample.frames) {
      assert.ok(frame.length === 1 || (frame[1].length === 63 && frame[2].length === 42));
    }
  }
});

test("The sample drawing stays inside the stage", () => {
  const hand = Array.from({ length: 21 }, (_, index) => ({ x: 0.3 + index / 100, y: 0.6 + (index % 4) / 20 }));
  const area = handArea([hand], 0.5, 4 / 3);
  const arcs = [];
  const context = new Proxy({}, {
    get: (_, name) => (...values) => { if (name === "arc") arcs.push(values); },
    set: () => true
  });

  drawSolidHand({ getContext: () => context }, hand, {
    aspect: 0.5, area, width: 400, height: 300, depth: hand.map(point => ({ ...point, z: 0 }))
  });
  assert.equal(arcs.length, 21);
  assert.ok(arcs.every(([x, y]) => x > 0 && x < 400 && y > 0 && y < 300));
});
