// Exercise the frontend with fake camera/recognizer/DOM adapters; no camera required.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const source = fs.readFileSync(path.join(__dirname, "../script.js"), "utf8");
const flush = () => new Promise(resolve => setImmediate(resolve));
const recognized = letter => ({ status: "recognized", letter, confidence: 0.9 });

function setup({ getUserMedia, predict } = {}) {
  const elements = new Map();
  const events = {};
  const timers = new Map();
  const frames = [];
  let loads = 0;
  let closed = 0;
  let timerId = 0;
  let now = 0;
  let nextResult = recognized("A");
  let stopCount = 0;
  const track = { onended: null, stop() { stopCount += 1; } };
  const stream = { getTracks: () => [track], getVideoTracks: () => [track] };
  const canvas = {
    getContext: () => ({ drawImage() {} })
  };
  const document = {
    getElementById(id) {
      if (!elements.has(id)) {
        elements.set(id, {
          textContent: "", disabled: false, style: {}, handlers: {},
          addEventListener(event, callback) { this.handlers[event] = callback; },
          async click() { if (!this.disabled) { await this.handlers.click(); await flush(); } }
        });
      }
      return elements.get(id);
    },
    createElement: () => canvas
  };
  Object.assign(document.getElementById("camera"), {
    videoWidth: 1280, videoHeight: 720, readyState: 2, play: async () => {}
  });
  vm.runInNewContext(source, {
    document, navigator: { mediaDevices: { getUserMedia: getUserMedia || (async () => stream) } },
    window: { addEventListener: (event, callback) => { events[event] = callback; } },
    performance: { now: () => now }, AbortController, console: { ...console, error() {} },
    setTimeout(callback, delay) { const id = ++timerId; timers.set(id, { callback, due: now + delay }); return id; },
    clearTimeout: id => timers.delete(id),
    drawHands() {},
    async loadHandRecognizer() {
      loads += 1;
      return {
        letters: [..."ABCDEFGHIKLMNOPQRSTUVWXY"],
        close() { closed += 1; },
        recognize(frame) {
          frames.push([frame.width, frame.height]);
          return predict ? predict(frames.length) : nextResult;
        }
      };
    }
  });
  return {
    element: id => document.getElementById(id), events, frames, stream,
    loads: () => loads,
    closed: () => closed,
    stopped: () => stopCount,
    setResult: value => { nextResult = value; },
    async advance() {
      await flush();
      const [id, timer] = [...timers.entries()].sort((a, b) => a[1].due - b[1].due)[0] || [];
      assert.ok(timer, "Expected scheduled work");
      timers.delete(id);
      now = timer.due;
      await timer.callback();
      await flush();
    },
    // Run every frame that is due in the next few milliseconds.
    async advanceTime(milliseconds) {
      const end = now + milliseconds;
      await flush();
      while (Math.min(...[...timers.values()].map(timer => timer.due)) <= end) { await this.advance(); }
      now = end;
    },
    timers
  };
}

test("stable letters, repeated Add Letter, and Clear Transcript while recognition continues", async () => {
  const ui = setup();
  await ui.element("startCamera").click();
  await ui.advanceTime(350);
  assert.equal(ui.element("addLetter").disabled, true);
  assert.equal(ui.element("recognitionStatus").textContent, "Hold the sign steady");
  await ui.advanceTime(150);
  assert.equal(ui.element("detectedLetter").textContent, "A");
  assert.equal(ui.element("addLetter").disabled, false);
  await ui.element("addLetter").click();
  await ui.element("addLetter").click();
  assert.equal(ui.element("transcript").textContent, "AA");
  await ui.element("clearText").click();
  assert.equal(ui.element("transcript").textContent, "No translation yet");
  assert.equal(ui.element("clearText").disabled, true);
  assert.equal(ui.element("stopCamera").disabled, false);
  ui.events.pagehide();
  assert.equal(ui.stopped(), 1);
  assert.equal(ui.timers.size, 0);
});

test("a letter survives brief dropouts and changes only when a new one wins the vote", async () => {
  const ui = setup();
  await ui.element("startCamera").click();
  await ui.advanceTime(500);
  ui.setResult({ status: "no_hand", letter: null, confidence: null, hands: [] });
  await ui.advanceTime(200);
  assert.equal(ui.element("detectedLetter").textContent, "A");
  assert.equal(ui.element("addLetter").disabled, false);
  assert.match(ui.element("recognitionStatus").textContent, /one hand/);
  await ui.advanceTime(700);
  assert.equal(ui.element("detectedLetter").textContent, "—");
  assert.equal(ui.element("addLetter").disabled, true);
  ui.setResult(recognized("B"));
  await ui.advanceTime(200);
  assert.equal(ui.element("addLetter").disabled, true);
  await ui.advanceTime(400);
  assert.equal(ui.element("detectedLetter").textContent, "B");
  ui.setResult(recognized("C"));
  await ui.advanceTime(200);
  assert.equal(ui.element("detectedLetter").textContent, "B");
  await ui.advanceTime(600);
  assert.equal(ui.element("detectedLetter").textContent, "C");
  ui.events.pagehide();
});

test("recognition failure clears accepted letter, preserves text, and recovers", async () => {
  let failed = false;
  const ui = setup({ predict: () => {
    if (failed) { throw new Error("WebAssembly memory error"); }
    return recognized("A");
  } });
  await ui.element("startCamera").click();
  await ui.advanceTime(500);
  await ui.element("addLetter").click();
  failed = true;
  await ui.advanceTime(70);
  assert.equal(ui.element("addLetter").disabled, true);
  assert.equal(ui.element("transcript").textContent, "A");
  assert.match(ui.element("errorMessage").textContent, /Recognition failed\. Retrying/);
  assert.match(ui.element("modelStatus").textContent, /Reloading/);
  // The broken recognizer is released and a new one loads after the delay.
  assert.equal(ui.closed(), 1);
  assert.equal(ui.loads(), 1);
  failed = false;
  await ui.advanceTime(2000);
  assert.equal(ui.loads(), 2);
  assert.equal(ui.element("addLetter").disabled, true);
  assert.match(ui.element("modelStatus").textContent, /Model ready/);
  await ui.advanceTime(500);
  assert.equal(ui.element("addLetter").disabled, false);
  assert.equal(ui.element("errorMessage").textContent, "");
  await ui.element("stopCamera").click();
  assert.equal(ui.element("transcript").textContent, "A");
});

test("one frame at a time; late results after stop/restart are ignored", async () => {
  const pending = [];
  const ui = setup({ predict: () => new Promise((resolve, reject) => pending.push({ resolve, reject })) });
  await ui.element("startCamera").click();
  assert.equal(ui.frames.length, 1);
  await flush();
  assert.equal(ui.frames.length, 1);
  assert.equal(ui.timers.size, 0);
  await ui.element("stopCamera").click();
  await ui.element("startCamera").click();
  assert.equal(ui.frames.length, 2);
  pending[0].resolve(recognized("Y"));
  await flush();
  assert.equal(ui.element("confidenceText").textContent, "Recognition confidence: —");
  assert.equal(ui.timers.size, 0);
  pending[1].resolve(recognized("B"));
  await flush();
  assert.equal(ui.element("confidenceText").textContent, "Recognition confidence: 90%");
  await ui.element("stopCamera").click();
  assert.equal(ui.timers.size, 0);
  await ui.element("startCamera").click();
  await ui.element("stopCamera").click();
  pending[2].reject(new Error("Stopped"));
  await flush();
  assert.equal(ui.element("errorMessage").textContent, "");
  assert.equal(ui.closed(), 0);
  assert.equal(ui.timers.size, 0);
});

test("frames are scaled to 640 pixels on the longer side", async () => {
  const ui = setup();
  await ui.element("startCamera").click();
  assert.deepEqual(ui.frames[0], [640, 360]);
  ui.events.pagehide();
});

test("camera permission denial and late permission after cancellation", async () => {
  const denied = setup({ getUserMedia: async () => { throw new DOMException("Denied", "NotAllowedError"); } });
  await denied.element("startCamera").click();
  assert.match(denied.element("errorMessage").textContent, /access denied/);
  assert.equal(denied.element("startCamera").disabled, false);
  assert.equal(denied.frames.length, 0);

  let grant;
  const ui = setup({ getUserMedia: () => new Promise(resolve => { grant = resolve; }) });
  const starting = ui.element("startCamera").click();
  await flush();
  await ui.element("stopCamera").click();
  grant(ui.stream);
  await starting;
  assert.equal(ui.stopped(), 1);
  assert.equal(ui.frames.length, 0);
  assert.equal(ui.element("startCamera").disabled, false);
});
