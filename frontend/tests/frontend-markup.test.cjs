
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

// Read the application's actual frontend files.

const html = fs.readFileSync(
  path.join(__dirname, "../index.html"),
  "utf8"
);

const javascript = fs.readFileSync(
  path.join(__dirname, "../script.js"),
  "utf8"
);

const css = fs.readFileSync(
  path.join(__dirname, "../style.css"),
  "utf8"
);

// Find all HTML element IDs.

const ids = Array.from(
  html.matchAll(/\bid\s*=\s*["']([^"']+)["']/g),
  match => match[1]
);

function findElement(id) {
  const tags = html.match(/<[a-z][^>]*>/gi) || [];

  return tags.find(tag => {
    const match = tag.match(
      /\bid\s*=\s*["']([^"']+)["']/
    );

    return match && match[1] === id;
  });
}

// TEST 1: IDs must be unique.

test("HTML element IDs are unique", () => {
  const uniqueIds = new Set(ids);

  assert.equal(
    uniqueIds.size,
    ids.length,
    "Duplicate HTML IDs were found"
  );
});

// TEST 2: All JavaScript element references must exist.

test("All JavaScript control IDs exist in HTML", () => {
  const references = Array.from(
    javascript.matchAll(/\belement\("([^"]+)"\)/g),
    match => match[1]
  );

  assert.ok(references.length > 20);

  for (const id of references) {
    assert.ok(
      ids.includes(id),
      `Missing HTML element: ${id}`
    );
  }
});

// TEST 3: Buttons must have the correct type and initial state.

test("Camera and transcript buttons have correct markup", () => {
  const buttonIds = [
    "startCamera", "stopCamera", "playSample", "undo", "addSpace", "clearText",
    "copyTranscript", "downloadTranscript", "suggestion0", "suggestion1", "suggestion2"
  ];
  // Everything waits for text or for the model, except the camera button.
  const initiallyDisabled = buttonIds.filter(id => id !== "startCamera" && !id.startsWith("suggestion"));

  for (const id of buttonIds) {
    const tag = findElement(id);

    assert.ok(tag, `Missing button: ${id}`);

    assert.match(
      tag,
      /^<button\b/i,
      `${id} must be a button`
    );

    assert.match(
      tag,
      /\btype=["']button["']/,
      `${id} must use type="button"`
    );

    assert.equal(
      /\bdisabled\b/.test(tag),
      initiallyDisabled.includes(id),
      `${id} has an incorrect initial state`
    );
  }
});

// TEST 4: Accessibility references must point to existing IDs.

test("ARIA labels and descriptions reference valid elements", () => {
  const references = html.matchAll(
    /\baria-(?:labelledby|describedby)\s*=\s*["']([^"']+)["']/g
  );

  for (const match of references) {
    const targets = match[1].trim().split(/\s+/);

    for (const target of targets) {
      assert.ok(
        ids.includes(target),
        `Invalid ARIA reference: ${target}`
      );
    }
  }

  const video = findElement("camera");

  assert.match(video, /\baria-label=["'][^"']+["']/);
  assert.match(video, /\bplaysinline\b/);
});

// TEST 5: Live regions and error messages must be identifiable.

test("Recognition and transcript updates have accessible status markup", () => {
  const statusIds = [
    "cameraStatus",
    "modelStatus",
    "recognitionStatus",
    "transcriptStatus"
  ];

  for (const id of statusIds) {
    const tag = findElement(id);

    assert.ok(tag, `Missing status element: ${id}`);

    assert.match(
      tag,
      /\brole=["']status["']/,
      `${id} must expose a status role`
    );
  }

  // Letters change several times a second, so only whole words are announced.
  assert.doesNotMatch(findElement("readingNow"), /aria-live|role=/);
  assert.match(html, /<label for="transcript"/);
  assert.match(html, /<label for="sampleChoice"/);

  const error = findElement("errorMessage");

  assert.match(
    error,
    /\brole=["']alert["']/
  );
});

test("The skeleton overlay is hidden from assistive technology", () => {
  const overlay = findElement("handOverlay");

  assert.match(overlay, /^<canvas\b/i);
  assert.match(overlay, /\baria-hidden=["']true["']/);
});

test("Recognition scripts load before the script that uses them", () => {
  const scripts = Array.from(
    html.matchAll(/<script\b[^>]*src=["']([^"']+)["']/gi),
    match => match[1].split("?")[0]
  );

  assert.deepEqual(scripts, [
    "hand-features.js", "sequence-model.js", "hand-recognizer.js", "hand-overlay.js",
    "word-builder.js", "word-suggestions.js", "transcript-export.js", "script.js"
  ]);
});

test("All scripts and the stylesheet share one version number", () => {
  const versions = Array.from(
    html.matchAll(/(?:src|href)="[\w-]+\.(?:js|css)(?:\?v=(\d+))?"/g), match => match[1]
  );

  assert.equal(versions.length, 9);
  assert.ok(versions[0]);
  assert.equal(new Set(versions).size, 1);
});

// Every measured number on the page names the report it comes from.
test("Numbers on the page match the committed reports", () => {
  const reports = path.join(__dirname, "../../reports");
  const numbers = Array.from(
    html.matchAll(/<span data-report="([^"]+)" data-(path|text)="([^"]+)"(?: data-unit="([^"]+)")?>([^<]+)<\/span>/g)
  );

  assert.equal(numbers.length, html.match(/data-report=/g).length);
  assert.ok(numbers.length >= 15);

  for (const [, file, kind, where, unit = "", shown] of numbers) {
    const report = fs.readFileSync(path.join(reports, file), "utf8");

    if (kind === "text") {
      assert.ok(report.includes(where), `${file} does not say "${where}"`);
      continue;
    }

    // Some keys contain dots, so try longer keys too.
    const find = (value, rest) => {
      if (rest === "") return value;
      for (const key of Object.keys(value ?? {})) {
        if (rest === key || rest.startsWith(`${key}.`)) {
          const found = find(value[key], rest.slice(key.length + 1));
          if (found !== undefined) return found;
        }
      }
      return undefined;
    };
    const value = find(JSON.parse(report), where);
    const digits = shown.replace("&nbsp;", " ").match(/[\d.,]+/)[0].replace(",", "");
    const scale = unit.startsWith("%") ? 100 : 1;
    const step = 10 ** -(digits.split(".")[1]?.length ?? 0);

    assert.equal(typeof value, "number", `${file}: ${where}`);
    // The reports keep four decimals, which can move a rounded half by a little.
    assert.ok(Math.abs(value * scale - Number(digits)) <= step / 2 + 0.006, `${where}: ${value} is shown as ${shown}`);
  }

  for (const [, width, row] of html.matchAll(/<rect width="([\d.]+)%"[\s\S]*?>([\d.]+)%<\/span>/g)) {
    assert.equal(width, row, "A bar does not match its number");
  }
});

// TEST 6: Keyboard navigation and frontend assets.

test("Keyboard navigation and frontend assets are present", () => {
  assert.match(
    html,
    /<a\b[^>]*href=["']#mainContent["'][^>]*>/i
  );

  const main = findElement("mainContent");

  assert.ok(main);
  assert.match(main, /^<main\b/i);
  assert.match(main, /\btabindex=["']-1["']/);

  assert.match(
    css,
    /\.skip-link:focus\s*\{/
  );

  assert.match(
    css,
    /:focus-visible\s*\{/
  );

  assert.match(
    html,
    /<link\b[^>]*href=["']style\.css\?v=\d+["'][^>]*>/i
  );

  assert.match(
    html,
    /<script\b[^>]*src=["']script\.js(?:\?v=\d+)?["'][^>]*>/i
  );

  assert.match(
    html,
    /<html\b[^>]*lang=["']en["'][^>]*>/i
  );

  assert.match(
    html,
    /name=["']viewport["']/
  );
});

// The pairs of text and background that the page uses.
test("Text colors have at least WCAG AA contrast", () => {
  const color = name => css.match(new RegExp(`--${name}: #([0-9a-f]{6})`))[1].match(/../g)
    .map(part => parseInt(part, 16) / 255)
    .map(value => value <= 0.04045 ? value / 12.92 : ((value + 0.055) / 1.055) ** 2.4);
  const light = name => color(name).reduce((sum, value, at) => sum + value * [0.2126, 0.7152, 0.0722][at], 0);
  const contrast = (...pair) => {
    const [low, high] = pair.map(light).sort((a, b) => a - b);
    return (high + 0.05) / (low + 0.05);
  };

  for (const [text, background, least] of [
    ["on-backdrop", "backdrop", 4.5], ["on-backdrop-soft", "backdrop", 4.5], ["hand", "backdrop", 4.5],
    ["on-backdrop-soft", "backdrop-deep", 4.5], ["on-backdrop-soft", "ink", 4.5], ["ink", "hand", 4.5],
    ["ink", "paper", 4.5], ["ink-soft", "paper", 4.5], ["ink", "mist", 4.5],
    ["line", "paper", 3], ["line", "mist", 3]
  ]) {
    assert.ok(contrast(text, background) >= least, `${text} on ${background}: ${contrast(text, background)}`);
  }
});
