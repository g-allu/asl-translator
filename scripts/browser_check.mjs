// Open the real page in headless Chrome. Play the samples and check the words that the
// model spells, check accessibility and layout, then start a fake camera and check that
// frames are read and nothing is sent over the network.
//
//   node scripts/browser_check.mjs
//   node scripts/browser_check.mjs --axe node_modules/axe-core/axe.min.js
//                                                (adds the axe accessibility rules)
//   node scripts/browser_check.mjs --screenshots folder
//   node scripts/browser_check.mjs --video L.y4m --expect L --report report.json
//   node scripts/browser_check.mjs --video clip.y4m --spell --seconds 20
//                                                (reports the words it reads)
//   node scripts/browser_check.mjs --mbps 20     (limits the download speed)
//   node scripts/browser_check.mjs --url https://g-allu.github.io/asl-translator/
//
// Needs Node 22 or newer and Chrome (or CHROME_PATH). No npm packages.
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import { setTimeout as wait } from "node:timers/promises";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";

const FRONTEND = path.join(path.dirname(fileURLToPath(import.meta.url)), "../frontend");
const PREFIX = "/asl-translator/"; // Same folder as GitHub Pages, to catch absolute paths.
const TYPES = {
  ".html": "text/html", ".css": "text/css", ".js": "text/javascript",
  ".mjs": "text/javascript", ".wasm": "application/wasm", ".svg": "image/svg+xml",
  ".json": "application/json", ".woff2": "font/woff2"
};
const CHROME = [
  process.env.CHROME_PATH,
  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
  "/usr/bin/google-chrome",
  "/usr/bin/chromium"
].find(candidate => candidate && fs.existsSync(candidate));

const { values: options } = parseArgs({
  options: {
    url: { type: "string" },
    video: { type: "string" },
    expect: { type: "string" },
    spell: { type: "boolean", default: false },
    "chrome-flag": { type: "string", multiple: true, default: [] },
    mbps: { type: "string" },
    seconds: { type: "string", default: "5" },
    report: { type: "string" },
    axe: { type: "string" },
    screenshots: { type: "string" }
  }
});

function serveFrontend() {
  const server = http.createServer((request, response) => {
    const { pathname } = new URL(request.url, "http://localhost");
    const file = path.join(FRONTEND, pathname.slice(PREFIX.length) || "index.html");

    if (!pathname.startsWith(PREFIX) || !file.startsWith(FRONTEND) || !fs.existsSync(file)) {
      response.writeHead(404).end();
      return;
    }

    response.writeHead(200, {
      "Content-Type": TYPES[path.extname(file)] || "application/octet-stream"
    });
    fs.createReadStream(file).pipe(response);
  });

  return new Promise(resolve =>
    server.listen(0, "127.0.0.1", () => resolve(server))
  );
}

async function openPage(profile) {
  const chrome = spawn(CHROME, [
    "--headless=new",
    `--user-data-dir=${profile}`,
    "--remote-debugging-port=0",
    "--no-first-run",
    "--window-size=1280,1000",
    "--use-fake-ui-for-media-stream",
    "--use-fake-device-for-media-stream",
    ...(options.video ? [`--use-file-for-fake-video-capture=${path.resolve(options.video)}`] : []),
    // CI runners have no GPU, so draw WebGL in software. They also often
    // cannot use Chrome's own sandbox.
    ...(process.env.CI ? ["--no-sandbox", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"] : []),
    ...options["chrome-flag"],
    "about:blank"
  ], { stdio: "ignore" });

  const portFile = path.join(profile, "DevToolsActivePort");
  for (let tries = 0; !fs.existsSync(portFile) || !fs.readFileSync(portFile, "utf8").includes("\n"); tries++) {
    assert.ok(tries < 600, "Chrome did not start within a minute");
    await wait(100);
  }
  const port = fs.readFileSync(portFile, "utf8").split("\n")[0];
  const targets = await (await fetch(`http://127.0.0.1:${port}/json`)).json();
  const socket = new WebSocket(targets.find(({ type }) => type === "page").webSocketDebuggerUrl);
  await new Promise((resolve, reject) => {
    socket.onopen = resolve;
    socket.onerror = () => reject(new Error("Could not connect to Chrome"));
  });

  const replies = new Map();
  const events = [];
  let id = 0;

  socket.onmessage = ({ data }) => {
    const message = JSON.parse(data);
    if (message.id) {
      const { resolve, reject } = replies.get(message.id);
      replies.delete(message.id);
      message.error ? reject(new Error(message.error.message)) : resolve(message.result);
    } else {
      events.push(message);
    }
  };

  const send = (method, params = {}) => new Promise((resolve, reject) => {
    replies.set(++id, { resolve, reject });
    socket.send(JSON.stringify({ id, method, params }));
  });

  async function evaluate(expression) {
    const { result, exceptionDetails } = await send("Runtime.evaluate", {
      expression, awaitPromise: true, returnByValue: true, userGesture: true
    });
    assert.ok(!exceptionDetails, exceptionDetails?.exception?.description);
    return result.value;
  }

  // Empty while the page is still being parsed.
  const text = id => evaluate(`document.getElementById("${id}")?.textContent.trim() ?? ""`);

  async function waitFor(id, pattern, seconds) {
    const end = Date.now() + seconds * 1000;
    let value = "";
    while (Date.now() < end) {
      value = await text(id);
      if (pattern.test(value)) {
        return value;
      }
      await wait(50);
    }
    for (const { method, params } of events) {
      if (method === "Runtime.consoleAPICalled" && params.type === "error") {
        console.error("Page error:", params.args.map(({ description, value }) => description ?? value).join(" ").slice(0, 600));
      }
    }
    throw new Error(`#${id} did not match ${pattern} in ${seconds} s. Last value: "${value}"`);
  }

  async function screenshot(name) {
    if (options.screenshots) {
      const { data } = await send("Page.captureScreenshot", { format: "png", captureBeyondViewport: false });
      fs.mkdirSync(options.screenshots, { recursive: true });
      fs.writeFileSync(path.join(options.screenshots, `${name}.png`), Buffer.from(data, "base64"));
    }
  }

  const layouts = [];

  // The page must fit every width, and pass the axe rules when axe is given.
  async function checkLayout(name) {
    await evaluate("window.scrollTo(0, 0)");
    for (const [width, height] of WIDTHS) {
      await send("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: 1, mobile: width < 600 });
      await wait(150);
      const wide = await evaluate("document.documentElement.scrollWidth");
      assert.ok(wide <= width, `The page is ${wide} px wide in a ${width} px window`);
      const small = await evaluate(`[...document.querySelectorAll("button, select, .characters label")]
        .filter(({ offsetHeight }) => offsetHeight && offsetHeight < 44).map(({ id }) => id)`);
      assert.deepEqual(small, [], "Controls lower than 44 px");
      if (options.axe && (width === 1440 || width === 390)) {
        await evaluate(`window.axe || (0, eval)(${JSON.stringify(fs.readFileSync(options.axe, "utf8"))}); 0`);
        const found = await evaluate(`axe.run(document, {
          runOnly: ["wcag2a", "wcag2aa", "wcag21a", "wcag21aa", "wcag22aa", "best-practice"]
        }).then(({ violations, incomplete }) => ({
          violations: violations.map(({ id, nodes }) => id + ": " + nodes.map(({ target, failureSummary }) => target + " " + failureSummary).join("; ")),
          incomplete: incomplete.map(({ id, nodes }) => id + ": " + nodes.map(({ target }) => target).join(" "))
        }))`);
        assert.deepEqual(found.violations, [], `Accessibility at ${width} px, ${name}`);
        layouts.push({ state: name, width, axeViolations: 0, axeUndecided: found.incomplete });
      } else {
        layouts.push({ state: name, width });
      }
      await screenshot(`${name}-${width}`);
      if (options.screenshots && name === "start" && (width === 1440 || width === 390)) {
        const full = await evaluate("document.documentElement.scrollHeight");
        await send("Emulation.setDeviceMetricsOverride", { width, height: full, deviceScaleFactor: 1, mobile: width < 600 });
        await wait(200);
        await screenshot(`full-${width}`);
      }
    }
    await send("Emulation.clearDeviceMetricsOverride");
    await wait(150);
  }

  // Tab through the page. Every stop must be visible and show where the focus is.
  async function checkKeyboard() {
    await evaluate("document.activeElement.blur(); window.scrollTo(0, 0)");
    const stops = [];
    for (let presses = 0; presses < 60; presses++) {
      for (const type of ["keyDown", "keyUp"]) {
        await send("Input.dispatchKeyEvent", { type, key: "Tab", code: "Tab", windowsVirtualKeyCode: 9 });
      }
      const stop = await evaluate(`(() => {
        const target = document.activeElement;
        const box = target.getBoundingClientRect();
        const { outlineStyle, outlineWidth } = getComputedStyle(target);
        return {
          id: target.id || target.getAttribute("href") || target.tagName,
          seen: box.width > 0 && outlineStyle !== "none" && parseFloat(outlineWidth) >= 2
        };
      })()`);
      if (stop.id === "BODY" || stops.includes(stop.id) && stop.id === stops[0]) break;
      assert.ok(stop.seen, `No visible focus on ${stop.id}`);
      stops.push(stop.id);
    }
    for (const id of ["startCamera", "playSample", "sampleChoice", "transcript", "lettersOnly"]) {
      assert.ok(stops.includes(id), `The keyboard does not reach ${id}: ${stops}`);
    }
    assert.ok(stops[0] === "#mainContent", "The skip link comes first");
    await evaluate("document.activeElement.blur(); window.scrollTo(0, 0)");
    return stops.length;
  }

  return { chrome, events, send, evaluate, text, waitFor, screenshot, checkLayout, checkKeyboard, layouts };
}

// What the model reads in each sample, including its one mistake.
const SAMPLES = ["OMAHA NEBRASKA", "HAMPTON VIRGINIA", "COLLEGE STATION TOXAS"];
const WIDTHS = [[1440, 900], [1024, 768], [768, 1024], [390, 844], [320, 640]];

async function checkSamples(page) {
  const text = () => page.evaluate(`document.getElementById("transcript").value`);
  const click = id => page.evaluate(`document.getElementById("${id}").click()`);

  for (const [index, expected] of SAMPLES.entries()) {
    await page.evaluate(`document.getElementById("sampleChoice").value = "${index}"`);
    await click("playSample");
    if (index === 2) {
      await wait(3000);
      await page.screenshot("sample");
    }
    await page.waitFor("recognitionStatus", /^Sample finished/, 30);
    assert.equal((await text()).trim(), expected, `sample ${index + 1}`);

    if (index === SAMPLES.length - 1) {
      await page.checkLayout("after-sample");
      // Correct the misread word by choosing a suggestion, then take that back.
      const offered = await page.evaluate(
        `[...document.querySelectorAll("#suggestions button:not([hidden])")].map(button => button.textContent)`
      );
      assert.ok(offered.includes("TEXAS"), `Suggestions: ${offered}`);
      await click(`suggestion${offered.indexOf("TEXAS")}`);
      assert.equal(await text(), "COLLEGE STATION TEXAS ");
      await click("undo");
      assert.equal((await text()).trim(), expected);
    }
    await click("clearText");
    assert.equal(await text(), "");
  }
  return SAMPLES.length;
}

assert.ok(CHROME, "Chrome was not found. Set CHROME_PATH to its executable.");

const server = options.url ? null : await serveFrontend();
const url = options.url || `http://127.0.0.1:${server.address().port}${PREFIX}`;
const profile = fs.mkdtempSync(path.join(os.tmpdir(), "asl-browser-check-"));
let chrome;

try {
  const page = await openPage(profile);
  chrome = page.chrome;
  await page.send("Network.enable");
  await page.send("Runtime.enable");
  await page.send("Log.enable");
  await page.send("Page.enable");

  if (options.mbps) {
    const bytesPerSecond = Number(options.mbps) * 1e6 / 8;
    await page.send("Network.emulateNetworkConditions", {
      offline: false, latency: 40,
      downloadThroughput: bytesPerSecond, uploadThroughput: bytesPerSecond
    });
  }

  const requests = () => page.events
    .filter(({ method }) => method === "Network.requestWillBeSent")
    .map(({ params }) => params.request);
  const sockets = () => page.events.filter(({ method }) => /webSocketCreated|webTransportCreated/.test(method));

  // Loading, with an empty cache. The samples work before the camera does.
  await page.send("Page.navigate", { url });
  await page.waitFor("modelStatus", /^(Letter model ready|Ready)/, 120);
  while (await page.evaluate(`document.getElementById("playSample").disabled`)) {
    await wait(20);
  }
  const samplesAfter = await page.evaluate("performance.now()");
  await page.waitFor("modelStatus", /^Ready/, 120);
  const readyAfter = await page.evaluate("performance.now()");
  while (!await page.evaluate("Boolean(suggester)")) {
    await wait(20);
  }
  const bytes = page.events
    .filter(({ method }) => method === "Network.loadingFinished")
    .reduce((total, { params }) => total + params.encodedDataLength, 0);
  const loadRequests = requests().length;

  let samplesRead = 0, keyboardStops = 0;
  if (!options.video) {
    await page.checkLayout("start");
    keyboardStops = await page.checkKeyboard();
    samplesRead = await checkSamples(page);
  }

  // Live camera. The page's own hand finder and model are timed without changing them.
  await page.evaluate(`{
    const original = recognizer.recognize;
    const push = reader.push;
    window.frameTimes = [];
    window.modelTimes = [];
    recognizer.recognize = (...input) => {
      const start = performance.now();
      const result = original(...input);
      frameTimes.push({ start, milliseconds: performance.now() - start, status: result.status });
      return result;
    };
    reader.push = frame => {
      const start = performance.now();
      const result = push(frame);
      modelTimes.push(performance.now() - start);
      return result;
    };
    document.getElementById("startCamera").click();
  }`);
  await page.waitFor("cameraStatus", /^Camera on$/, 15);

  if (options.expect) {
    await page.waitFor("readingNow", new RegExp(`^${options.expect}$`), 15);
  } else if (options.spell) {
    await wait(500);
  } else {
    await page.waitFor("recognitionStatus", /^Show one hand to the camera$/, 15);
  }

  await page.evaluate("void (frameTimes.length = 0)");
  await wait(Number(options.seconds) * 1000);
  const frames = await page.evaluate("frameTimes");
  const skeletonPixels = await page.evaluate(`(() => {
    const { width, height } = handOverlay;
    return handOverlay.getContext("2d").getImageData(0, 0, width, height)
      .data.filter((value, index) => index % 4 === 3 && value > 0).length;
  })()`);

  // A dataset video shows a person, so only Chrome's test pattern is saved as a picture.
  if (!options.video) {
    await page.screenshot("camera");
  }
  const read = await page.evaluate(`document.getElementById("transcript").value`);
  const modelTimes = (await page.evaluate("modelTimes")).sort((a, b) => a - b);

  await page.evaluate(`document.getElementById("stopCamera").click()`);
  await page.waitFor("cameraStatus", /^Camera off$/, 5);

  const problems = page.events.flatMap(({ method, params }) => {
    if (method === "Runtime.exceptionThrown") {
      return [params.exceptionDetails.exception?.description || params.exceptionDetails.text];
    }
    if (method === "Log.entryAdded" && params.entry.level === "error" && !/favicon/.test(params.entry.url || "")) {
      return [`${params.entry.text} ${params.entry.url || ""}`];
    }
    return [];
  });
  const all = requests();
  const origin = new URL(url).origin;
  const times = frames.map(({ milliseconds }) => milliseconds).sort((a, b) => a - b);
  const percentile = share => Number(times[Math.floor(share * (times.length - 1))].toFixed(1));
  const elapsed = frames.at(-1).start - frames[0].start;

  const report = {
    url,
    video: options.spell ? "dataset video" : options.video ? "dataset still image" : "Chrome test pattern (no hand)",
    machine: `${os.cpus()[0].model}, ${Math.round(os.totalmem() / 2 ** 30)} GB, ${os.platform()} ${os.release()}`,
    browser: (await page.send("Browser.getVersion")).product,
    downloadLimitMbps: options.mbps ? Number(options.mbps) : null,
    loadToSamplesReadyMs: Math.round(samplesAfter),
    loadToCameraReadyMs: Math.round(readyAfter),
    downloadedMB: Number((bytes / 1e6).toFixed(2)),
    framesPerSecond: Number(((frames.length - 1) / elapsed * 1000).toFixed(1)),
    frameMs: { median: percentile(0.5), p95: percentile(0.95) },
    sequenceModel: {
      medianMs: Number(modelTimes[Math.floor(modelTimes.length / 2)].toFixed(2)),
      p95Ms: Number(modelTimes[Math.floor(modelTimes.length * 0.95)].toFixed(2))
    },
    ...(options.video ? { textRead: read } : { samplesReadAsExpected: samplesRead, keyboardStops, layoutsThatFit: page.layouts }),
    statuses: [...new Set(frames.map(({ status }) => status))],
    requestsWhileLoading: loadRequests,
    requestsWhileCameraOn: all.length - loadRequests,
    requestsToOtherHosts: all.filter(request => !/^(data|blob):/.test(request.url) && new URL(request.url).origin !== origin).map(request => request.url),
    requestsWithABody: all.filter(request => request.hasPostData || request.method !== "GET").length,
    socketsOpened: sockets().length,
    pageErrors: problems
  };

  console.log(JSON.stringify(report, null, 2));
  if (options.report) {
    fs.writeFileSync(options.report, `${JSON.stringify(report, null, 2)}\n`);
  }

  assert.equal(report.requestsWhileCameraOn, 0, "The page made requests while the camera was on");
  assert.deepEqual(report.requestsToOtherHosts, []);
  assert.equal(report.requestsWithABody, 0);
  assert.equal(report.socketsOpened, 0);
  assert.deepEqual(problems, []);
  if (!options.spell) {
    assert.equal(skeletonPixels > 0, Boolean(options.expect), "Unexpected skeleton drawing");
  }
  console.log("Browser check passed.");
} finally {
  if (chrome && chrome.exitCode === null) {
    const exited = new Promise(resolve => chrome.once("exit", resolve));
    chrome.kill();
    await exited;
  }
  server?.close();
  server?.closeAllConnections();
  // Chrome's helper processes can still be writing here for a moment. A leftover
  // temporary folder must not hide the result of the check.
  try {
    fs.rmSync(profile, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 });
  } catch (error) {
    console.warn(`Could not remove ${profile}: ${error.message}`);
  }
}
