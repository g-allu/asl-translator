// Measure the page's own word building and suggestions on validation clips.
//
//   ASL_DATA=... python -m ml.page_events events.json
//   node scripts/evaluate_words.mjs events.json
//
// Writes reports/word-building/validation.json, and frontend/words/confusions.json,
// which holds how often the model misread each letter. Suggestions are always scored
// with the confusions of the other signers, never with those of the same signer.
import fs from "node:fs";
import { createRequire } from "node:module";
import path from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = path.join(path.dirname(fileURLToPath(import.meta.url)), "..");
const require = createRequire(import.meta.url);
const { createWordBuilder, PAUSE_MS } = require("../frontend/word-builder.js");
const { createSuggester, LETTERS } = require("../frontend/word-suggestions.js");

const events = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
const wordList = fs.readFileSync(path.join(ROOT, "frontend/words/english.txt"), "utf8").trim().split("\n");
const known = new Set(wordList);

const round = value => Number(value.toFixed(4));
const onlyWords = text => /^[a-z ]+$/.test(text);

// Cheapest edit path as [true, read] pairs, like align in ml/sequence_scores.py.
function align(truth, read) {
  const cost = Array.from({ length: truth.length + 1 }, (_, i) => new Int32Array(read.length + 1).fill(i));
  for (let j = 0; j <= read.length; j++) cost[0][j] = j;
  for (let i = 1; i <= truth.length; i++) {
    for (let j = 1; j <= read.length; j++) {
      cost[i][j] = Math.min(
        cost[i - 1][j - 1] + (truth[i - 1] !== read[j - 1]), cost[i - 1][j] + 1, cost[i][j - 1] + 1
      );
    }
  }
  const pairs = [];
  for (let i = truth.length, j = read.length; i || j;) {
    if (i && j && cost[i][j] === cost[i - 1][j - 1] + (truth[i - 1] !== read[j - 1])) {
      pairs.push([truth[--i], read[--j]]);
    } else if (i && cost[i][j] === cost[i - 1][j] + 1) {
      pairs.push([truth[--i], ""]);
    } else {
      pairs.push(["", read[--j]]);
    }
  }
  return pairs.reverse();
}

function scores(pairsOfText) {
  let edits = 0, characters = 0, spaces = 0, readSpaces = 0, rightSpaces = 0;
  for (const [truth, read] of pairsOfText) {
    for (const [a, b] of align(truth, read)) {
      edits += a !== b;
      characters += a !== "";
      spaces += a === " ";
      readSpaces += b === " ";
      rightSpaces += a === " " && b === " ";
    }
  }
  return {
    clips: pairsOfText.length, characters, characterErrorRate: round(edits / characters),
    ...(spaces && { spaces, spacesFound: round(rightSpaces / spaces), spacesThatAreRight: round(rightSpaces / readSpaces) })
  };
}

// The page's text for one clip. Frames without news are left out, because the
// builder only reacts to characters, to a hand, and to time without one.
function pageText(clip, { mode = "letters", pauseMs = PAUSE_MS, keep = () => true, whole = false } = {}) {
  const builder = createWordBuilder({ pauseMs });
  const visible = time => clip.hand.some(([first, last]) => first <= time && time <= last);
  const frames = clip.runs[mode].filter(keep).map(([time, added]) => ({ time, added }));
  for (const [at, [first, last]] of clip.hand.entries()) {
    frames.push({ time: first }, { time: last });
    const back = clip.hand[at + 1]?.[0] ?? Infinity;
    if (last + pauseMs < back && last + pauseMs <= clip.end) {
      frames.push({ time: last + pauseMs });
    }
  }
  frames.sort((a, b) => a.time - b.time);
  for (const { time, added = null } of frames) {
    builder.push({ time, added, seen: visible(time) });
  }
  const text = builder.text.toLowerCase();
  return whole ? text : text.trim();
}

const score = (clips, options) => scores(clips.map(clip => [clip.text, pageText(clip, options)]));
const words = events.clips.filter(({ text }) => onlyWords(text));
const report = { modelSha256: events.model_sha256, pauseMs: PAUSE_MS };

// --- Characters ---

const raw = mode => clip => [clip.text, clip.runs[mode].map(([, character]) => character).join("")];
report.defaultCharacters = {
  note: "A to Z and space, on validation phrases made only of letters and spaces.",
  modelOutput: scores(words.map(raw("letters"))),
  withThePagesSpaces: score(words),
  allCharactersAllowedInstead: scores(words.map(raw("all")))
};
report.allCharacters = {
  note: "Letters, digits, and symbols, on all validation phrases.",
  modelOutput: scores(events.clips.map(raw("all"))),
  withThePagesSpaces: score(events.clips, { mode: "all" })
};
const signers = [...new Set(words.map(({ signer }) => signer))].sort();
report.defaultCharactersErrorOfEachSigner = signers
  .map(signer => score(words.filter(clip => clip.signer === signer)).characterErrorRate)
  .sort((a, b) => a - b);

// --- Spaces from pauses ---

report.spacesFromPauses = Object.fromEntries([
  ["realPhrases", words], ["twoPhrasesWithTheHandAwayFor1500Ms", events.clips_with_pauses],
  ["madeUpHeldLetters", events.held_letters_with_spaces]
].map(([name, clips]) => [name, Object.fromEntries(
  [Infinity, 400, 600, 800, 1000, 1500].map(pauseMs => [pauseMs === Infinity ? "off" : pauseMs, score(clips, { pauseMs })])
)]));

// A rule the page does not use: also add a space after this long without a new
// character, even if the hand is still there.
function withStillPauses(clip, stillMs) {
  let text = "", before = null;
  for (const [time, character] of clip.runs.letters) {
    if (before !== null && time - before >= stillMs && !text.endsWith(" ")) text += " ";
    if (character !== " " || (text && !text.endsWith(" "))) text += character;
    if (character !== " ") before = time;
  }
  return [clip.text, text.trim()];
}
report.spacesWhileTheHandIsStill = Object.fromEntries([1000, 1500, 2000, 3000].map(stillMs => [stillMs, {
  realPhrases: scores(words.map(clip => withStillPauses(clip, stillMs))).characterErrorRate,
  madeUpHeldLetters: scores(events.held_letters.map(clip => withStillPauses(clip, stillMs))).characterErrorRate
}]));

// --- Guards against letters that nobody signed ---

function visibleFor(clip, time) {
  let since = null, until = null;
  for (const [first, last] of clip.hand) {
    if (first > time) break;
    since = until !== null && first - until <= 250 ? since : first;
    until = last;
  }
  return since === null ? 0 : time - since;
}
const guards = { none: () => () => true };
for (const limit of [0.4, 0.5, 0.6]) guards[`confidenceAtLeast${limit}`] = () => ([, , confidence]) => confidence >= limit;
for (const limit of [140, 210, 300]) guards[`handVisibleFor${limit}Ms`] = clip => ([time]) => visibleFor(clip, time) >= limit;
report.guards = Object.fromEntries(Object.entries(guards).map(([name, guard]) => {
  const rate = clips => scores(clips.map(clip => [clip.text, pageText(clip, { keep: guard(clip) })])).characterErrorRate;
  return [name, {
    realPhrases: rate(words), madeUpHeldLetters: rate(events.held_letters),
    restingHandsWithACharacter: events.resting_hands.filter(clip => pageText(clip, { keep: guard(clip) })).length,
    charactersBeforeSigning: events.clips.reduce((total, clip) => {
      const before = run => run[0] < clip.signing_ms[0] - 300;
      return total + clip.runs.letters.filter(run => before(run) && guard(clip)(run)).length;
    }, 0)
  }];
}));
report.guards.restingHands = events.resting_hands.length;

// --- Does a low confidence mean a mistake? ---

const sure = { below: [0, 0], above: [0, 0] };
const UNSURE = 0.6;
for (const clip of words) {
  const runs = clip.runs.letters;
  let at = 0;
  for (const [a, b] of align(...raw("letters")(clip))) {
    if (b === "") continue;
    const group = runs[at++][2] < UNSURE ? sure.below : sure.above;
    group[0]++;
    group[1] += a !== b;
  }
}
report.confidence = {
  limit: UNSURE,
  below: { characters: sure.below[0], wrong: round(sure.below[1] / sure.below[0]) },
  above: { characters: sure.above[0], wrong: round(sure.above[1] / sure.above[0]) }
};

// --- Letter confusions ---

const emptyCounts = () => Object.fromEntries([...LETTERS, "extra"].map(row => [row, Array(LETTERS.length + 1).fill(0)]));
const bySigner = Object.fromEntries(signers.map(signer => [signer, emptyCounts()]));
for (const clip of words) {
  for (const [a, b] of align(clip.text, pageText(clip))) {
    if (a === " " || b === " ") continue;
    bySigner[clip.signer][a || "extra"][b ? LETTERS.indexOf(b) : LETTERS.length]++;
  }
}
function confusions(without) {
  const total = emptyCounts();
  for (const [signer, counts] of Object.entries(bySigner)) {
    if (signer === without) continue;
    for (const [row, values] of Object.entries(counts)) values.forEach((value, index) => { total[row][index] += value; });
  }
  return total;
}
fs.writeFileSync(
  path.join(ROOT, "frontend/words/confusions.json"),
  `{\n${Object.entries(confusions()).map(([row, values]) => `"${row}":${JSON.stringify(values)}`).join(",\n")}\n}\n`
);

// --- Suggestions ---

// [signed word, read word] for each signed word, or null where a space was missed or added.
function readWords(truth, read) {
  const found = [];
  let signed = "", letters = "", clean = true;
  const finish = right => {
    found.push([signed, clean && right ? letters : null]);
    signed = letters = "";
    clean = right;
  };
  for (const [a, b] of align(truth, read)) {
    if (a === " ") {
      finish(b === " ");
    } else {
      signed += a;
      clean &&= b !== " ";
      letters += b === " " ? "" : b;
    }
  }
  finish(true);
  return found;
}

// For comparison: one cost for every wrong letter, one for missed, and one for extra letters.
const sameForAllLetters = {
  signed: [...LETTERS].map((_, row) => Float64Array.from({ length: 27 }, (_, column) => column === row ? 0.05 : column === 26 ? 3 : 4)),
  extra: new Float64Array(26).fill(5)
};

function suggestions(clips, options) {
  const made = {};
  const result = {
    words: 0, readRight: 0, spaceMissedOrAdded: 0, misread: 0, misreadInWordList: 0, firstSuggestion: 0, oneOfThree: 0,
    halfSpelled: { words: 0, oneOfThree: 0 }, twoWordsReadAsOne: { pairs: 0, pairsInWordList: 0, oneOfThree: 0 }
  };
  const times = [];
  for (const clip of clips) {
    const { suggest } = made[clip.signer ?? ""] ??= createSuggester(wordList, confusions(clip.signer), options);
    const read = pageText(clip);
    // Like the page: a last word without a space after it may still go on.
    const open = !pageText(clip, { whole: true }).endsWith(" ");
    const found = readWords(clip.text, read);
    for (const [at, [signed, letters]] of found.entries()) {
      result.words++;
      if (letters !== null && known.has(signed) && signed.length >= 5 && letters.length >= 4) {
        result.halfSpelled.words++;
        result.halfSpelled.oneOfThree += suggest(letters.slice(0, Math.ceil(letters.length / 2)), { unfinished: true }).includes(signed);
      }
      if (letters === null) result.spaceMissedOrAdded++;
      else if (letters === signed) result.readRight++;
      else {
        result.misread++;
        result.misreadInWordList += known.has(signed);
        const start = performance.now();
        const offered = suggest(letters, { unfinished: open && at === found.length - 1 });
        times.push(performance.now() - start);
        result.firstSuggestion += offered[0] === signed;
        result.oneOfThree += offered.includes(signed);
      }
    }
    const signedWords = clip.text.split(" ");
    for (let at = 1; at < signedWords.length; at++) {
      const pair = signedWords.slice(at - 1, at + 1);
      if (read.split(" ").includes(pair.join(""))) {
        result.twoWordsReadAsOne.pairs++;
        result.twoWordsReadAsOne.pairsInWordList += pair.every(word => known.has(word));
        result.twoWordsReadAsOne.oneOfThree += suggest(pair.join("")).includes(pair.join(" "));
      }
    }
  }
  times.sort((a, b) => a - b);
  return {
    ...result,
    rightAtOnce: round(result.readRight / result.words),
    rightAfterChoosing: round((result.readRight + result.oneOfThree) / result.words),
    millisecondsPerMisreadWord: { median: round(times[Math.floor(times.length / 2)]), p95: round(times[Math.floor(times.length * 0.95)]) }
  };
}

report.suggestions = {
  note: "Words whose spaces were read right can be corrected. Confusions always come from other signers.",
  names_and_places: suggestions(words),
  names_and_places_with_the_same_costs_for_all_letters: suggestions(words, { costs: sameForAllLetters }),
  names_and_places_without_word_frequency: suggestions(words, { frequencyWeight: 0 }),
  common_words_made_up: suggestions(events.common_words),
  common_words_made_up_without_word_frequency: suggestions(events.common_words, { frequencyWeight: 0 }),
  common_words_made_up_with_the_same_costs_for_all_letters: suggestions(events.common_words, { costs: sameForAllLetters })
};

const output = path.join(ROOT, "reports/word-building/validation.json");
fs.mkdirSync(path.dirname(output), { recursive: true });
fs.writeFileSync(output, `${JSON.stringify(report, null, 2)}\n`);
console.log(JSON.stringify(report, null, 1));
