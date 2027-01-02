// The page promises that camera video stays on the device, so everything it
// loads must come from this site and must be the files that were reviewed.
const assert = require("node:assert/strict");
const crypto = require("node:crypto");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

const frontend = path.join(__dirname, "..");
const vendor = path.join(frontend, "vendor/mediapipe");
const read = name => fs.readFileSync(path.join(frontend, name), "utf8");

test("Vendored MediaPipe files match their recorded checksums", () => {
  const recorded = [...fs.readFileSync(path.join(vendor, "README.md"), "utf8")
    .matchAll(/^([0-9a-f]{64}) {2}(\S+)$/gm)];

  assert.equal(recorded.length, 4);

  for (const [, expected, name] of recorded) {
    const actual = crypto.createHash("sha256")
      .update(fs.readFileSync(path.join(vendor, name)))
      .digest("hex");

    assert.equal(actual, expected, name);
  }
});

test("Vendored MediaPipe code has no usage-logging client", () => {
  for (const name of ["vision_bundle.mjs", "vision_wasm_internal.js"]) {
    const source = fs.readFileSync(path.join(vendor, name), "utf8");

    // "type.googleapis.com/..." is a protobuf type name, not an address.
    const contacted = source.match(/odml\.pa|play\.google\.com|x-goog-api-key|https?:\/\/[\w.-]*(?:google|gstatic)[\w.-]*/);

    assert.equal(contacted?.[0], undefined, name);
  }
});

test("The page blocks connections to other hosts", () => {
  const policy = read("index.html").match(
    /http-equiv="Content-Security-Policy"\s+content="([^"]+)"/
  )?.[1];

  assert.ok(policy, "Missing Content-Security-Policy");
  assert.match(policy, /default-src 'none'/);
  assert.match(policy, /connect-src 'self'(;|$)/);
  assert.doesNotMatch(policy, /https?:|\*/);
});

test("Page code loads only relative files and never calls the prediction API", () => {
  for (const name of [
    "index.html", "style.css", "script.js", "hand-features.js", "hand-recognizer.js", "hand-overlay.js",
    "sequence-model.js", "word-builder.js", "word-suggestions.js", "transcript-export.js"
  ]) {
    // Links that a visitor follows may point elsewhere. Nothing else may.
    const source = read(name).replace(/<a href="https:[^"]+">/g, "<a>");

    assert.doesNotMatch(source, /https?:\/\//, name);
    assert.doesNotMatch(source, /["'`]\/[a-z]/i, `${name} has a root-relative path`);
    assert.doesNotMatch(source, /api\/|FormData|toBlob|sendBeacon|WebSocket/, name);
  }
});
