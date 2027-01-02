// Run the real script.js and its helpers against a small stand-in for the page.
// The camera, the hand finder, the letter model, and the clock are made up.
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const root = path.join(__dirname, "..");
const read = name => fs.readFileSync(path.join(root, name), "utf8");
const source = read("script.js");
const flush = async () => {
  for (let round = 0; round < 5; round++) {
    await new Promise(resolve => setImmediate(resolve));
  }
};

const HAND = Array.from({ length: 21 }, (_, index) => ({ x: index / 50, y: index / 40, z: 0 }));
const noHand = { status: "no_hand", hands: [], world: null };
// A frame with a hand. The stand-in letter model reads the character it carries.
const sign = (character, confidence = 0.9) => ({
  status: "hand", hands: [HAND], world: Object.assign([...HAND], { character, confidence })
});

function createElement(document, id) {
  const handlers = {};
  let text = "";
  const element = {
    id, disabled: false, hidden: false, checked: id === "lettersOnly", value: id === "sampleChoice" ? "0" : "",
    textWrites: 0, children: [], dataset: {}, title: "", className: "",
    clientWidth: 400, clientHeight: 300, selectionStart: 0, selectionEnd: 0, scrollTop: 0, scrollHeight: 0,
    style: { setProperty() {} },
    classList: {
      names: new Set(),
      toggle(name, on) { on ? this.names.add(name) : this.names.delete(name); }
    },
    get textContent() { return this.children.length ? this.children.map(child => child.textContent).join("") : text; },
    set textContent(value) { text = value; this.children = []; this.textWrites++; },
    replaceChildren(...children) { this.children = children; },
    contains(other) {
      return other === element || id === "suggestions" && /^suggestion\d$/.test(other?.id);
    },
    setSelectionRange(start, end) { this.selectionStart = start; this.selectionEnd = end; },
    focus() { document.activeElement = element; },
    addEventListener(event, callback) { handlers[event] = callback; },
    fire(event) { return handlers[event]?.({}); },
    async click() {
      if (!element.disabled && !element.hidden) {
        document.activeElement = element;
        await handlers.click?.({});
        await flush();
      }
    },
    play: async () => {},
    getContext: () => ({ drawImage() {} })
  };
  return element;
}

function createPage({ getUserMedia, loadHandRecognizer, fetchFails = () => false, drawHands, clipboard, samples } = {}) {
  const elements = new Map();
  const windowEvents = {};
  const timers = new Map();
  const log = { hands: [], downloads: [], frames: [], readerResets: 0, allowed: [], stopped: 0, loads: 0, closed: 0 };
  let now = 0;
  let timerId = 0;
  let nextResult = noHand;

  const document = {
    activeElement: null,
    currentScript: { src: "https://page.test/asl-translator/script.js?v=5" },
    getElementById(id) {
      if (!elements.has(id)) {
        elements.set(id, createElement(document, id));
      }
      return elements.get(id);
    },
    createElement: () => createElement(document, "")
  };
  document.body = createElement(document, "body");
  document.activeElement = document.body;
  Object.assign(document.getElementById("camera"), { videoWidth: 1280, videoHeight: 720, readyState: 2 });

  const track = { onended: null, stop() { log.stopped++; } };
  const stream = { getTracks: () => [track], getVideoTracks: () => [track] };
  const point = index => [index * 100, index * 50, 0];
  const sampleFrames = samples ?? [{
    signed: "hi", aspect: 1,
    frames: [[0], ...["h", "i"].map((_, at) => [
      100 * (at + 1), Array.from({ length: 21 }, (_, index) => point(index)).flat(),
      Array.from({ length: 21 }, (_, index) => point(index).slice(0, 2)).flat()
    ])]
  }];
  let sampleLetters = "";

  const sandbox = {
    document, console: { ...console, error() {} }, URL, AbortController, Blob,
    navigator: {
      clipboard, mediaDevices: { getUserMedia: getUserMedia || (async () => stream) }
    },
    performance: { now: () => now },
    setTimeout(callback, delay) { timers.set(++timerId, { callback, due: now + delay }); return timerId; },
    clearTimeout: id => timers.delete(id),
    async fetch(address, options) {
      const name = address.replace("https://page.test/asl-translator/", "");
      log.downloads.push(name);
      const failure = fetchFails(name, options);
      if (failure) {
        return failure === true ? { ok: false, status: 503 } : failure;
      }
      return {
        ok: true,
        arrayBuffer: async () => new ArrayBuffer(8),
        text: async () => read(name.split("?")[0]),
        json: async () => name.startsWith("samples/") ? sampleFrames : JSON.parse(read(name.split("?")[0]))
      };
    },
    AslSequence: {
      createSequenceReader(buffer, { allowed }) {
        log.allowed.push(allowed);
        return {
          push(frame) {
            log.frames.push(frame);
            const added = frame.world?.character ??
              (frame.world && sampleLetters ? sampleLetters[0] : null);
            if (frame.world && !frame.world.character) {
              sampleLetters = sampleLetters.slice(1);
            }
            return { added: added || null, confidence: frame.world?.confidence ?? 0.9 };
          },
          reset() { log.readerResets++; }
        };
      }
    },
    AslWordBuilder: require("../word-builder.js"),
    AslWords: require("../word-suggestions.js"),
    AslHandDrawing: {
      drawHands: drawHands || ((canvas, hands) => log.hands.push(hands.length)),
      drawSolidHand: (canvas, hand) => log.hands.push(hand ? "solid" : "empty"),
      handArea: () => [0, 0, 1, 1]
    },
    AslExport: require("../transcript-export.js"),
    async loadHandRecognizer(signal) {
      log.loads++;
      if (loadHandRecognizer) {
        return loadHandRecognizer(signal, log);
      }
      return {
        close() { log.closed++; },
        recognize(frame) {
          log.size = [frame.width, frame.height];
          const result = typeof nextResult === "function" ? nextResult() : nextResult;
          // One character per setResult, like the real model.
          if (result.world?.character) {
            nextResult = { ...result, world: [...result.world] };
          }
          return result;
        }
      };
    }
  };
  sandbox.window = sandbox;
  sandbox.addEventListener = (event, callback) => { windowEvents[event] = callback; };
  sandbox.globalThis = sandbox;
  vm.createContext(sandbox);
  vm.runInContext(source, sandbox);

  const page = {
    log, stream, track, windowEvents, timers,
    element: id => document.getElementById(id),
    text: id => document.getElementById(id).textContent,
    get transcript() { return document.getElementById("transcript").value; },
    suggestions: () => [0, 1, 2].map(index => document.getElementById(`suggestion${index}`))
      .filter(({ hidden }) => !hidden).map(({ textContent }) => textContent),
    focused: () => document.activeElement?.id,
    flush,
    setResult: value => { nextResult = value; },
    spellSample: letters => { sampleLetters = letters; },
    async advance(milliseconds) {
      const end = now + milliseconds;
      await flush();
      for (;;) {
        const [id, timer] = [...timers].sort((a, b) => a[1].due - b[1].due)[0] ?? [];
        if (!timer || timer.due > end) break;
        timers.delete(id);
        now = Math.max(now, timer.due);
        timer.callback(); // Not awaited: some tests keep a frame waiting.
        await flush();
      }
      now = end;
    },
    // Sign characters one after the other. "_" is a frame without a hand.
    async sign(characters, confidence) {
      for (const character of characters) {
        nextResult = character === "_" ? noHand : sign(character, confidence);
        await page.advance(70);
      }
    },
    type(text) {
      const transcript = document.getElementById("transcript");
      transcript.value = text;
      transcript.fire("input");
    }
  };
  return page;
}

module.exports = { createPage, flush, sign, noHand };
