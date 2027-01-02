// Compares a number in a text with the committed report it comes from.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

const REPORTS = path.join(__dirname, "../../reports");

// Some keys contain dots, so try longer keys too.
function find(value, where) {
  if (where === "") return value;
  for (const key of Object.keys(value ?? {})) {
    if (where === key || where.startsWith(`${key}.`)) {
      const found = find(value[key], where.slice(key.length + 1));
      if (found !== undefined) return found;
    }
  }
  return undefined;
}

// where: a path in a JSON report. percent: the report has a share, the text a percentage.
function checkNumber(shown, file, where, percent) {
  const value = find(JSON.parse(fs.readFileSync(path.join(REPORTS, file), "utf8")), where);
  const digits = shown.replace("&nbsp;", " ").match(/[\d.,]+/)[0].replaceAll(",", "");
  const step = 10 ** -(digits.split(".")[1]?.length ?? 0);

  assert.equal(typeof value, "number", `${file}: ${where}`);
  // The reports keep four decimals, which can move a rounded half by a little.
  assert.ok(
    Math.abs(value * (percent ? 100 : 1) - Number(digits)) <= step / 2 + 0.006,
    `${where}: ${value} is shown as ${shown}`
  );
}

function checkQuote(file, quote) {
  assert.ok(fs.readFileSync(path.join(REPORTS, file), "utf8").includes(quote), `${file} does not say "${quote}"`);
}

module.exports = { checkNumber, checkQuote };
