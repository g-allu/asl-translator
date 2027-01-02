// What the page does with cameras, samples, letters, and words.
const assert = require("node:assert/strict");
const test = require("node:test");

const { createPage, flush, sign, noHand } = require("./page-harness.cjs");

async function started(options) {
  const page = createPage(options);
  await page.flush();
  await page.element("startCamera").click();
  return page;
}

test("The samples are ready before the camera's larger files", async () => {
  let finish;
  const page = createPage({ loadHandRecognizer: () => new Promise(resolve => { finish = resolve; }) });

  assert.equal(page.element("playSample").disabled, true);
  await page.flush();
  assert.equal(page.element("playSample").disabled, false);
  assert.match(page.text("modelStatus"), /^Letter model ready/);
  finish({ recognize: () => noHand, close() {} });
  await page.flush();
  assert.match(page.text("modelStatus"), /^Ready/);
  assert.equal(page.element("stopCamera").disabled, true);
  // Models and lists carry the version of the scripts.
  assert.ok(page.log.downloads.every(name => name.endsWith("?v=5")), String(page.log.downloads));
});

test("Letters appear as they are signed, without a click", async () => {
  const page = await started();

  assert.equal(page.text("cameraStatus"), "Camera on");
  await page.sign("hello");
  assert.equal(page.transcript, "HELLO");
  assert.equal(page.text("readingNow"), "HELLO");
  await page.advance(600);
  assert.equal(page.text("recognitionStatus"), "Reading");
  assert.equal(page.text("transcriptCount"), "5 characters, 1 word");
});

test("Every frame reaches the model, also without a hand", async () => {
  const page = await started();

  page.setResult(noHand);
  await page.advance(700);
  const before = page.log.frames.length;
  assert.ok(before >= 8);
  assert.equal(page.log.frames.at(-1).world, null);
  assert.match(page.text("recognitionStatus"), /Show one hand/);
  page.setResult({ status: "multiple_hands", hands: [[], []], world: null });
  await page.advance(70);
  assert.equal(page.log.frames.length, before + 1);
  assert.equal(page.log.frames.at(-1).world, null);
  await page.advance(700);
  assert.match(page.text("recognitionStatus"), /only one hand/);
});

test("A frame carries the time, the image points, and the picture's shape", async () => {
  const page = await started();

  await page.sign("a");
  const frame = page.log.frames.at(-1);
  assert.equal(frame.aspect, 640 / 360);
  assert.equal(frame.image.length, 21);
  assert.equal(frame.world.length, 21);
  assert.ok(frame.time > page.log.frames[0].time);
  assert.deepEqual(page.log.size, [640, 360]);
});

test("Lowering the hand adds one space", async () => {
  const page = await started();

  await page.sign("hi");
  page.setResult(noHand);
  await page.advance(900);
  assert.equal(page.transcript, "HI");
  await page.advance(3000);
  assert.equal(page.transcript, "HI ");
  assert.equal(page.text("transcriptStatus"), "Read HI");
  await page.sign(" yo");
  assert.equal(page.transcript, "HI YO");
});

test("Unsure letters are marked until the word is changed", async () => {
  const page = await started();
  const marked = () => page.element("readingNow").children.map(({ className }) => className);

  await page.sign("c");
  await page.sign("a", 0.4);
  await page.sign("t");
  assert.deepEqual(marked(), ["", "unsure", ""]);
  await page.element("undo").click();
  assert.deepEqual(marked(), ["", ""]);
});

test("A suggestion replaces the word, can be undone, and keeps the keyboard focus", async () => {
  const page = await started();

  await page.sign("toxas");
  assert.ok(page.suggestions().includes("TEXAS"), String(page.suggestions()));
  const at = page.suggestions().indexOf("TEXAS");
  await page.element(`suggestion${at}`).click();
  assert.equal(page.transcript, "TEXAS ");
  assert.equal(page.text("transcriptStatus"), "Changed TOXAS to TEXAS");
  assert.equal(page.focused(), "undo");
  await page.element("undo").click();
  assert.equal(page.transcript, "TOXAS");
});

test("Suggestions hold still under a moving pointer and still fix their own word", async () => {
  const page = await started();

  await page.sign("toxas");
  const shown = page.suggestions();
  page.element("suggestions").fire("pointermove");
  await page.sign(" up");
  assert.deepEqual(page.suggestions(), shown);
  await page.element(`suggestion${shown.indexOf("TEXAS")}`).click();
  assert.equal(page.transcript, "TEXAS UP");
});

test("Text is never replaced without a choice", async () => {
  const page = await started();

  await page.sign("zqxj ");
  await page.advance(2000);
  assert.equal(page.transcript, "ZQXJ ");
});

test("Space, Undo, Clear, and typing work together", async () => {
  const page = await started();
  const space = page.element("addSpace");

  assert.equal(space.disabled, true);
  assert.equal(page.element("undo").disabled, true);
  await page.sign("ok");
  await space.click();
  assert.equal(page.transcript, "OK ");
  assert.equal(space.disabled, true);
  page.type("OK then ");
  await page.sign("go");
  assert.equal(page.transcript, "OK then GO");
  await page.element("clearText").click();
  assert.equal(page.transcript, "");
  assert.equal(page.element("clearText").disabled, true);
  assert.equal(page.focused(), "undo");
  await page.element("undo").click();
  assert.equal(page.transcript, "OK then GO");
});

test("New letters do not move the cursor of someone who is typing", async () => {
  const page = await started();
  const transcript = page.element("transcript");

  await page.sign("helo");
  transcript.focus();
  transcript.setSelectionRange(3, 3);
  await page.sign("x");
  assert.equal(page.transcript, "HELOX");
  assert.deepEqual([transcript.selectionStart, transcript.selectionEnd], [3, 3]);
});

test("Digits and symbols are a separate choice", async () => {
  const page = createPage();

  await page.flush();
  assert.deepEqual(page.log.allowed, ["abcdefghijklmnopqrstuvwxyz "]);
  page.element("lettersOnly").checked = false;
  page.element("allCharacters").checked = true;
  page.element("allCharacters").fire("change");
  assert.equal(page.log.allowed.at(-1), null);
});

test("A sample runs through the model without a camera", async () => {
  let asked = 0;
  const page = createPage({ getUserMedia: async () => { asked++; } });

  await page.flush();
  page.spellSample("hx");
  await page.element("playSample").click();
  assert.equal(page.element("stage").dataset.source, "sample");
  assert.equal(page.element("playSample").disabled, true);
  await page.advance(150);
  assert.equal(page.transcript, "H");
  await page.advance(3000);
  // The text is what the model read, not the recorded answer.
  assert.equal(page.transcript, "HX");
  assert.match(page.text("recognitionStatus"), /Sample finished\. The person signed HI/);
  assert.equal(page.element("playSample").disabled, false);
  assert.equal(page.focused(), "playSample");
  assert.equal(asked, 0);
  assert.equal(page.timers.size, 0);
});

test("Starting the camera ends a sample, and the text stays", async () => {
  const page = createPage();

  await page.flush();
  page.spellSample("hi");
  await page.element("playSample").click();
  await page.advance(150);
  await page.element("startCamera").click();
  assert.equal(page.element("stage").dataset.source, "camera");
  assert.equal(page.transcript, "H ");
  await page.sign("a");
  assert.equal(page.transcript, "H A");
});

test("The model starts fresh with every recording", async () => {
  const page = await started();
  const before = page.log.readerResets;

  await page.sign("a");
  await page.element("stopCamera").click();
  assert.equal(page.transcript, "A");
  await page.element("startCamera").click();
  assert.equal(page.log.readerResets, before + 1);
  assert.equal(page.transcript, "A ");
});

test("Stopping, leaving, and disconnecting release the camera", async () => {
  const page = await started();

  await page.element("stopCamera").click();
  assert.equal(page.log.stopped, 1);
  assert.equal(page.text("cameraStatus"), "Camera off");
  assert.equal(page.timers.size, 0);
  assert.equal(page.element("startCamera").disabled, false);

  await page.element("startCamera").click();
  page.windowEvents.pagehide();
  assert.equal(page.log.stopped, 2);

  await page.element("startCamera").click();
  page.track.onended();
  assert.equal(page.log.stopped, 3);
  assert.match(page.text("errorMessage"), /disconnected/);
  assert.equal(page.timers.size, 0);
});

test("Camera problems are explained", async () => {
  for (const [name, message] of [
    ["NotAllowedError", /denied/], ["NotFoundError", /No camera/], ["NotReadableError", /Another app/],
    ["OtherError", /https or localhost/]
  ]) {
    const page = await started({
      getUserMedia: async () => { throw Object.assign(new Error(name), { name }); }
    });

    assert.match(page.text("errorMessage"), message);
    assert.equal(page.text("cameraStatus"), "Camera error");
    assert.equal(page.element("startCamera").disabled, false);
    assert.equal(page.element("stopCamera").disabled, true);
  }
});

test("Permission that arrives after Stop is not used", async () => {
  let grant;
  const page = createPage({ getUserMedia: () => new Promise(resolve => { grant = resolve; }) });

  await page.flush();
  const starting = page.element("startCamera").click();
  await flush();
  assert.equal(page.element("startCamera").disabled, true);
  await page.element("stopCamera").click();
  // The prompt is still open, but the page can start again.
  assert.equal(page.element("startCamera").disabled, false);
  grant(page.stream);
  await starting;
  assert.equal(page.log.stopped, 1);
  assert.equal(page.log.frames.length, 0);
  assert.equal(page.element("startCamera").disabled, false);
});

test("Late results after a restart are ignored", async () => {
  const pending = [];
  const page = await started({
    loadHandRecognizer: async () => ({
      close() {}, recognize: () => new Promise((resolve, reject) => pending.push({ resolve, reject }))
    })
  });

  assert.equal(pending.length, 1);
  await page.element("stopCamera").click();
  await page.element("startCamera").click();
  assert.equal(pending.length, 2);
  pending[0].resolve(sign("y"));
  await page.flush();
  assert.equal(page.transcript, "");
  pending[1].resolve(sign("b"));
  await page.flush();
  assert.equal(page.transcript, "B");
  await page.advance(70);
  await page.element("stopCamera").click();
  pending[2].reject(new Error("Stopped"));
  await page.flush();
  assert.equal(page.text("errorMessage"), "");
  assert.equal(page.timers.size, 0);
});

test("The camera and the page share one download", async () => {
  let finish;
  const page = createPage({ loadHandRecognizer: () => new Promise(resolve => { finish = resolve; }) });

  await page.flush();
  await page.element("startCamera").click();
  assert.equal(page.log.loads, 1);
  finish({ recognize: () => noHand, close() {} });
  await page.advance(800);
  assert.equal(page.log.loads, 1);
  assert.match(page.text("recognitionStatus"), /Show one hand/);
});

test("A hand finder that breaks is replaced, and the text stays", async () => {
  const page = await started();

  await page.sign("a");
  page.setResult(() => { throw new Error("WebAssembly memory error"); });
  await page.advance(70);
  assert.match(page.text("errorMessage"), /stopped working/);
  assert.equal(page.log.closed, 1);
  page.setResult(noHand);
  await page.advance(2100);
  assert.equal(page.log.loads, 2);
  assert.equal(page.text("errorMessage"), "");
  await page.sign("b");
  assert.equal(page.transcript, "A B");
});

test("A failed letter model download is reported and tried again", async () => {
  let fail = true;
  const page = createPage({ fetchFails: name => fail && name.startsWith("models/") });

  await page.flush();
  assert.match(page.text("modelStatus"), /Loading failed/);
  assert.equal(page.element("playSample").disabled, true);
  await page.element("startCamera").click();
  assert.match(page.text("errorMessage"), /could not be loaded/);
  fail = false;
  await page.advance(2100);
  assert.match(page.text("modelStatus"), /^Ready/);
  assert.equal(page.element("playSample").disabled, false);
  await page.sign("a");
  assert.equal(page.transcript, "A");
});

test("A stalled download times out, is tried again, and its late result is released", async () => {
  const finish = [];
  const signals = [];
  let closed = 0;
  const loaded = () => ({ recognize: () => noHand, close() { closed++; } });
  const page = createPage({
    loadHandRecognizer: signal => new Promise(resolve => { finish.push(resolve); signals.push(signal); })
  });

  await page.flush();
  await page.element("startCamera").click();
  await page.advance(180000);
  assert.equal(signals[0].aborted, true);
  assert.match(page.text("errorMessage"), /Trying again/);
  await page.advance(2000);
  assert.equal(finish.length, 2);
  finish[0](loaded());
  await page.flush();
  assert.equal(closed, 1);
  finish[1](loaded());
  await page.advance(100);
  assert.match(page.text("modelStatus"), /^Ready/);
  assert.equal(closed, 1);
});

test("Without WebGL the camera is released, and samples still work", async () => {
  const page = await started({
    loadHandRecognizer: async () => { throw Object.assign(new Error("No WebGL"), { name: "NotSupportedError" }); }
  });

  assert.match(page.text("errorMessage"), /WebGL is off/);
  assert.equal(page.log.stopped, 1);
  assert.equal(page.timers.size, 0);
  page.spellSample("hi");
  await page.element("playSample").click();
  await page.advance(3000);
  assert.equal(page.transcript, "HI");
});

test("A hand that comes and goes does not flood the status", async () => {
  const page = await started();

  page.setResult(noHand);
  await page.advance(800);
  const before = page.element("recognitionStatus").textWrites;
  for (let time = 0; time < 20; time++) {
    page.setResult(time % 2 ? noHand : sign(null));
    await page.advance(70);
  }
  assert.equal(page.element("recognitionStatus").textWrites, before);
});

test("An old permission request does not disturb a newer one", async () => {
  const grants = [];
  const page = createPage({ getUserMedia: () => new Promise(resolve => grants.push(resolve)) });

  await page.flush();
  page.element("startCamera").click();
  await flush();
  await page.element("stopCamera").click();
  page.element("startCamera").click();
  await flush();
  grants[0](page.stream);
  await flush();
  assert.equal(page.element("startCamera").disabled, true);
  assert.equal(page.log.stopped, 1);
  grants[1](page.stream);
  await flush();
  assert.equal(page.text("cameraStatus"), "Camera on");
});

test("Samples and word lists are downloaded again after a failure", async () => {
  let fail = true;
  const page = createPage({ fetchFails: name => fail && /^(samples|words)/.test(name) });

  await page.flush();
  assert.equal(page.element("playSample").disabled, true);
  fail = false;
  await page.advance(3000);
  assert.equal(page.element("playSample").disabled, false);
  page.type("toxas");
  assert.ok(page.suggestions().includes("TEXAS"));
});

test("Missing word lists do not stop reading", async () => {
  const page = await started({ fetchFails: name => name.startsWith("words/") });

  await page.sign("helo");
  assert.equal(page.transcript, "HELO");
  assert.deepEqual(page.suggestions(), []);
});

test("A broken drawing does not stop reading or stopping", async () => {
  const page = await started({ drawHands() { throw new Error("Canvas is broken"); } });

  await page.sign("a");
  assert.equal(page.transcript, "A");
  await page.element("stopCamera").click();
  assert.equal(page.log.stopped, 1);
});

test("Unchanged messages are not written again", async () => {
  const page = await started();

  page.setResult(noHand);
  await page.advance(800);
  const ids = ["recognitionStatus", "cameraStatus", "modelStatus", "errorMessage", "transcriptStatus"];
  const before = ids.map(id => page.element(id).textWrites);
  await page.advance(600);
  assert.deepEqual(ids.map(id => page.element(id).textWrites), before);
});

test("Copy and download use exactly the text on the page", async () => {
  const copied = [];
  const page = await started({ clipboard: { writeText: async text => { copied.push(text); } } });

  assert.equal(page.element("copyTranscript").disabled, true);
  await page.sign("hi you");
  await page.element("copyTranscript").click();
  assert.deepEqual(copied, ["HI YOU"]);
  assert.equal(page.text("transcriptStatus"), "Text copied");
  await page.element("clearText").click();
  assert.equal(page.element("downloadTranscript").disabled, true);
});
