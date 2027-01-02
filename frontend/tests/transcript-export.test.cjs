const assert = require("node:assert/strict");
const test = require("node:test");

const {
  getStatistics, copyTranscript, downloadTranscript, initializeExport
} = require("../transcript-export.js");

function createEnvironment({ clipboard, clickFails = false } = {}) {
  const elements = {};
  const log = { created: [], revoked: [], removed: 0, timers: [] };
  const element = () => ({
    value: "", textContent: "", disabled: false, handlers: {},
    addEventListener(event, callback) { this.handlers[event] = callback; }
  });
  const link = {
    style: {},
    click() { if (clickFails) { throw new Error("Blocked"); } log.clicked = { ...link }; },
    remove() { log.removed++; }
  };

  return {
    log,
    document: {
      getElementById: id => elements[id] ??= element(),
      createElement: () => link,
      body: { appendChild() {} }
    },
    navigator: { clipboard },
    Blob,
    URL: {
      createObjectURL(blob) { log.created.push(blob); return "blob:text"; },
      revokeObjectURL: url => log.revoked.push(url)
    },
    setTimeout: callback => log.timers.push(callback)
  };
}

test("Characters and words are counted", () => {
  assert.deepEqual(getStatistics(""), { characters: 0, words: 0 });
  assert.deepEqual(getStatistics("   "), { characters: 3, words: 0 });
  assert.deepEqual(getStatistics(" HI  THERE\nYOU "), { characters: 15, words: 3 });
});

test("Copy passes on the exact text and refuses empty text or a missing clipboard", async () => {
  const copied = [];
  const clipboard = { writeText: async text => { copied.push(text); } };

  await copyTranscript(" HI YOU ", clipboard);
  assert.deepEqual(copied, [" HI YOU "]);
  await assert.rejects(copyTranscript("  ", clipboard), /no text/);
  await assert.rejects(copyTranscript("HI"), /unavailable/);
});

test("Download holds the exact text and releases its address", async () => {
  const env = createEnvironment();

  downloadTranscript("HI YOU", env);
  assert.equal(await env.log.created[0].text(), "HI YOU");
  assert.equal(env.log.clicked.download, "asl-transcript.txt");
  assert.equal(env.log.removed, 1);
  env.log.timers[0]();
  assert.deepEqual(env.log.revoked, ["blob:text"]);
  assert.throws(() => downloadTranscript(" ", env), /no text/);
});

test("The buttons and the count follow the text", () => {
  const env = createEnvironment();
  const find = env.document.getElementById;
  const update = initializeExport(env);

  assert.equal(find("copyTranscript").disabled, true);
  find("transcript").value = "A";
  update();
  assert.equal(find("copyTranscript").disabled, false);
  assert.equal(find("downloadTranscript").disabled, false);
  assert.equal(find("transcriptCount").textContent, "1 character, 1 word");
});

test("Problems with copying and downloading are explained", async () => {
  const env = createEnvironment({
    clickFails: true, clipboard: { writeText: async () => { throw new Error("Denied"); } }
  });
  const find = env.document.getElementById;

  find("transcript").value = "HI";
  initializeExport(env);
  await find("copyTranscript").handlers.click();
  assert.match(find("transcriptStatus").textContent, /copy it yourself/);
  find("downloadTranscript").handlers.click();
  assert.match(find("transcriptStatus").textContent, /did not allow the download/);
  assert.equal(env.log.removed, 1);
  assert.equal(env.log.timers.length, 1);
});

test("A copy that finishes after the text changed says nothing", async () => {
  let finish;
  const env = createEnvironment({ clipboard: { writeText: () => new Promise(resolve => { finish = resolve; }) } });
  const find = env.document.getElementById;

  find("transcript").value = "HI";
  const update = initializeExport(env);
  const copying = find("copyTranscript").handlers.click();
  find("transcript").value = "";
  update();
  finish();
  await copying;
  assert.equal(find("transcriptStatus").textContent, "");
});
