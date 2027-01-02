// Open the real page in headless Chrome with a fake camera and check that the
// model loads, frames are recognized, and nothing is sent over the network.
//
//   node scripts/browser_check.mjs
//   node scripts/browser_check.mjs --video L.y4m --expect L --report report.json
//   node scripts/browser_check.mjs --mbps 20     (limits the download speed)
//   node scripts/browser_check.mjs --video clip.y4m --spell --seconds 20
//                                                (also reads words with the sequence model)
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
  ".mjs": "text/javascript", ".wasm": "application/wasm"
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
    screenshot: { type: "string" }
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
    assert.ok(tries < 150, "Chrome did not start");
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

  return { chrome, events, send, evaluate, text, waitFor };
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

  // Loading, with an empty cache.
  await page.send("Page.navigate", { url });
  await page.waitFor("modelStatus", /^Model ready/, 120);
  const readyAfter = await page.evaluate("performance.now()");
  const bytes = page.events
    .filter(({ method }) => method === "Network.loadingFinished")
    .reduce((total, { params }) => total + params.encodedDataLength, 0);

  // The page does not use the sequence model yet, so load it here.
  if (options.spell) {
    await page.evaluate(`(async () => {
      const began = performance.now();
      const script = document.createElement("script");
      script.src = "sequence-model.js";
      await new Promise((resolve, reject) => {
        script.onload = resolve;
        script.onerror = reject;
        document.head.append(script);
      });
      const model = await (await fetch("models/asl-sequence.bin")).arrayBuffer();
      const start = performance.now();
      window.reader = AslSequence.createSequenceReader(model);
      window.spelling = { text: "", times: [], startMs: performance.now() - start, loadMs: performance.now() - began, bytes: model.byteLength };
    })()`);
  }
  const loadRequests = requests().length;

  // Live camera. The page's own recognizer is timed without changing it.
  await page.evaluate(`{
    const original = recognizer.recognize;
    window.frameTimes = [];
    recognizer.recognize = (...input) => {
      const start = performance.now();
      const result = original(...input);
      frameTimes.push({ start, milliseconds: performance.now() - start, status: result.status });
      if (window.reader) {
        const before = performance.now();
        const { added } = reader.push({
          time: start, world: result.world, image: result.hands[0], aspect: canvas.width / canvas.height
        });
        spelling.times.push(performance.now() - before);
        spelling.text += added ?? "";
      }
      return result;
    };
    document.getElementById("startCamera").click();
  }`);
  await page.waitFor("cameraStatus", /^Camera Active$/, 15);

  if (options.expect) {
    await page.waitFor("detectedLetter", new RegExp(`^${options.expect}$`), 15);
    await page.evaluate(`document.getElementById("addLetter").click()`);
    assert.equal(await page.text("transcript"), options.expect);
  } else if (options.spell) {
    await page.evaluate("new Promise(resolve => setTimeout(resolve, 500))");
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

  if (options.screenshot) {
    const { data } = await page.send("Page.captureScreenshot", { format: "png" });
    fs.writeFileSync(options.screenshot, Buffer.from(data, "base64"));
  }

  await page.evaluate(`document.getElementById("stopCamera").click()`);
  await page.waitFor("cameraStatus", /^Camera Off$/, 5);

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

  const spelling = options.spell ? await page.evaluate("spelling") : null;
  spelling?.times.sort((a, b) => a - b);

  const report = {
    url,
    video: options.spell ? "dataset video" : options.video ? "dataset still image" : "Chrome test pattern (no hand)",
    machine: `${os.cpus()[0].model}, ${Math.round(os.totalmem() / 2 ** 30)} GB, ${os.platform()} ${os.release()}`,
    browser: (await page.send("Browser.getVersion")).product,
    downloadLimitMbps: options.mbps ? Number(options.mbps) : null,
    loadToModelReadyMs: Math.round(readyAfter),
    downloadedMB: Number((bytes / 1e6).toFixed(2)),
    framesPerSecond: Number(((frames.length - 1) / elapsed * 1000).toFixed(1)),
    frameMs: { median: percentile(0.5), p95: percentile(0.95) },
    ...(spelling && {
      sequenceModel: {
        text: spelling.text,
        modelMB: Number((spelling.bytes / 1e6).toFixed(2)),
        loadToReadyMs: Number(spelling.loadMs.toFixed(1)),
        startMs: Number(spelling.startMs.toFixed(1)),
        medianMs: Number(spelling.times[Math.floor(spelling.times.length / 2)].toFixed(2)),
        p95Ms: Number(spelling.times[Math.floor(spelling.times.length * 0.95)].toFixed(2))
      }
    }),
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
