const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { checkNumber, checkQuote } = require("./report-numbers.cjs");

const ROOT = path.join(__dirname, "../..");
const readme = fs.readFileSync(path.join(ROOT, "README.md"), "utf8");

const TEST = "sequence-model/test.json";
const CLIPS = "fluent_clips";
const SHARED = "24_shared_letters_only.character_error_rate";
const WORDS = "word-building/validation.json";
const NAMES = "suggestions.names_and_places";

// Text from the README with a measured number in braces, and where that number comes from:
// a path in a JSON report, or { quote } for words in a report's text.
const NUMBERS = [
  ["on {4,419 recorded clips}", TEST, "clips"],
  ["from {15 unseen signers}", TEST, "signers"],
  ["voting rule | {89.8%}", TEST, `${CLIPS}.classifier_page_rule.${SHARED}`],
  ["tuned for fluent spelling | {53.8%}", TEST, `${CLIPS}.classifier_tuned_rule.${SHARED}`],
  ["sequence model** | **{8.5%}**", TEST, `${CLIPS}.sequence_model.${SHARED}`],
  ["the error is {9.4%}", TEST, `${CLIPS}.sequence_model.all_characters.character_error_rate`],
  ["range from {1.75% to 30.1%}", "sequence-model/README.md", { quote: "range from 1.75% to 30.1% on the 24 letters" }],
  ["{45%} of words", WORDS, `${NAMES}.rightAtOnce`],
  ["{58%} when", WORDS, `${NAMES}.rightAfterChoosing`],
  ["reads {14.6 frames per second}", "word-building/live-page-spelling.json", "framesPerSecond"],
  ["median of {4.5 ms}", "word-building/live-page-spelling.json", "sequenceModel.medianMs"],
  ["{4.32 MB} file", "sequence-model/README.md", { quote: "4.32 MB with 8-bit weights" }],
  ["{4 causal convolutions and 2 GRU layers}", "sequence-model/README.md", { quote: "4 causal convolutions over 7 frames, 2 GRU layers" }],
  ["a {24.3 MB} first visit", "word-building/live-page.json", "downloadedMB"],
  ["{432 voting rules}", "sequence-model/settings.json", "classifier_rules_tried"],
  ["still got {53.8%} wrong", TEST, `${CLIPS}.classifier_tuned_rule.${SHARED}`],
  ["only {23} of", "fingerspelling-data/stored-landmarks.json", "values_stored_per_hand"],
  ["of the {63 values}", "fingerspelling-data/stored-landmarks.json", "values_needed_per_hand"],
  ["{43,155 clips}", "fingerspelling-data/extraction-run.json", "planned_clips"],
  ["{15 GitHub Actions machines}", "fingerspelling-data/extraction-run.json", "jobs_succeeded"],
  ["{68.5%} of spaces", WORDS, "spacesFromPauses.realPhrases.1000.spacesFound"],
  ["{68.5%} of spaces", WORDS, "spacesFromPauses.realPhrases.off.spacesFound"],
  ["from {11.9%}", WORDS, "guards.none.realPhrases"],
  ["to {16.6%}", WORDS, "guards.confidenceAtLeast0.6.realPhrases"],
  ["from {78.2%}", "browser-recognition/test-split.json", "python.recall_all_images"],
  ["to {80.0%}", "hand-detection/test-split.json", "python.recall_all_images"],
  ["Only {5 test clips}", TEST, "left_handed_clips.clips"],
  ["confidence of {0.6} raised", "word-building/README.md", { quote: "Confidence at least 0.6 | 16.6%" }],
  ["On the {24 letters} both", "sequence-model/README.md", { quote: "Only the 24 letters both models know" }],
  ["on the {24 letters}.", "sequence-model/README.md", { quote: "30.1% on the 24 letters" }],
  ["the {24-letter} classifier", "word-building/README.md", { quote: "the 24-letter classifier" }],
  ["<br>{21 hand points}", "fingerspelling-data/README.md", { quote: "x, y, and z for 21 points" }],
  ["up to {15 frames}<br>", "browser-recognition/README.md", { quote: "the page limits itself to 15" }],
  ["(its limit is {15})", "browser-recognition/README.md", { quote: "the page limits itself to 15" }]
];

test("Numbers in the README match the committed reports", () => {
  // Every number before the instructions needs an entry. Link addresses do not count.
  let unchecked = readme.slice(0, readme.indexOf("## Run Locally")).replace(/\]\([^)]*\)/g, "]");

  for (const [text, file, source] of NUMBERS) {
    const [, before, shown, after] = text.match(/^(.*)\{(.+)\}(.*)$/);

    assert.ok(readme.includes(before + shown + after), `The README does not say "${before + shown + after}"`);
    if (source.quote) {
      checkQuote(file, source.quote);
      for (const number of shown.match(/\d[\d.,]*/g)) {
        assert.ok(source.quote.includes(number), `"${source.quote}" does not say ${number}`);
      }
    } else {
      checkNumber(shown, file, source, shown.includes("%"));
    }
    unchecked = unchecked.replace(before + shown + after, before + after);
  }

  const words = fs.readFileSync(path.join(ROOT, "frontend/words/english.txt"), "utf8").trim().split("\n").length;
  const wordCount = `${words.toLocaleString("en-US")} English words`;
  assert.ok(readme.includes(wordCount), `The word list has ${wordCount}`);
  unchecked = unchecked.replace(wordCount, "").replaceAll("Apple M4", "");

  assert.deepEqual(unchecked.match(/.{0,30}\d.{0,20}/g), null, "These numbers need an entry in NUMBERS");
});

test("Links between the documents lead to files", () => {
  for (const name of ["README.md", "docs/API.md", "docs/DEVELOPMENT.md"]) {
    const text = fs.readFileSync(path.join(ROOT, name), "utf8");

    for (const [, link] of text.matchAll(/\]\((?!https?:)([^)#]+)[^)]*\)/g)) {
      assert.ok(fs.existsSync(path.join(ROOT, path.dirname(name), link)), `${name}: ${link}`);
    }
  }
});
