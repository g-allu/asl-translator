// Suggest English words for letters that may have been misread.
//
// A word scores well when it is common and when the model's known mistakes explain
// how it could have been read as the typed letters. words/confusions.json holds
// how often the model read each signed letter as something else, and
// words/english.txt the words, most frequent first.
(function (root) {
  "use strict";

  const LETTERS = "abcdefghijklmnopqrstuvwxyz";
  // Chosen on validation phrases by scripts/evaluate_words.mjs.
  const SETTINGS = {
    frequencyWeight: 0.35,
    smoothing: 0.5,
    completionStart: 2,
    completionLetter: 0.2,
    missedSpace: 1.5,
    worst: 18
  };

  // Costs are negative log probabilities. counts has one row per signed letter
  // ("extra" is a letter that nobody signed) and one column per read letter plus
  // a last column for missed letters.
  function costsFrom(counts, smoothing) {
    const columns = LETTERS.length + 1;
    const total = values => values.reduce((sum, value) => sum + value, 0);
    const signed = [...LETTERS].map(letter => {
      const row = counts[letter];
      const all = total(row) + smoothing * columns;
      return Float64Array.from(row, count => -Math.log((count + smoothing) / all));
    });
    const letters = total([...LETTERS].map(letter => total(counts[letter])));
    const extra = Float64Array.from(
      counts.extra.slice(0, LETTERS.length),
      count => -Math.log((count + smoothing) / (letters + smoothing * columns))
    );

    return { signed, extra };
  }

  function createSuggester(wordList, counts, options = {}) {
    const settings = { ...SETTINGS, ...options };
    const { signed, extra } = options.costs || costsFrom(counts, settings.smoothing);

    const rarities = new Map();

    // Alphabetical order puts words with the same beginning next to each other,
    // so their shared table rows are worked out once.
    const words = wordList
      .map((word, rank) => ({
        word,
        letters: Uint8Array.from(word, letter => letter.charCodeAt(0) - 97),
        rarity: settings.frequencyWeight * Math.log(rank + 10)
      }))
      .sort((a, b) => (a.word < b.word ? -1 : 1));

    for (let index = 1; index < words.length; index++) {
      const [before, after] = [words[index - 1].letters, words[index].letters];
      let shared = 0;
      while (shared < before.length && before[shared] === after[shared]) {
        shared++;
      }
      words[index].shared = shared;
    }
    if (words.length) {
      words[0].shared = 0;
    }
    words.forEach(({ word, rarity }) => rarities.set(word, rarity));

    // The likeliest way to read the letters as two known words without a space.
    function splitInTwo(text) {
      let best = null;

      for (let at = 1; at < text.length && !rarities.has(text); at++) {
        const cost = settings.missedSpace +
          rarities.get(text.slice(0, at)) + rarities.get(text.slice(at));

        if (cost < (best?.cost ?? settings.worst)) {
          best = { word: `${text.slice(0, at)} ${text.slice(at)}`, cost };
        }
      }

      return best;
    }

    // The words, or pairs of words, that best explain the typed letters, without
    // the typed word itself.
    // unfinished also allows longer words that begin with something similar.
    function suggest(typed, { count = 3, unfinished = false } = {}) {
      const text = typed.toLowerCase();

      if (!/^[a-z]{2,24}$/.test(text)) {
        return [];
      }

      const read = Uint8Array.from(text, letter => letter.charCodeAt(0) - 97);
      const size = read.length;
      // rows[i][j]: cost of signing a word's first i letters and reading j letters.
      const rows = [new Float64Array(size + 1)];
      // endings[i]: lowest cost when the rest of the word is still to come.
      const endings = [Infinity];

      for (let column = 1; column <= size; column++) {
        rows[0][column] = rows[0][column - 1] + extra[read[column - 1]];
      }

      const best = [splitInTwo(text)].filter(Boolean);
      let hopeless = Infinity; // Words that share this many letters cannot win.

      for (const { word, letters, rarity, shared } of words) {
        if (shared >= hopeless) {
          continue;
        }
        hopeless = Infinity;

        for (let length = shared + 1; length <= letters.length; length++) {
          const above = rows[length - 1];
          const row = rows[length] ||= new Float64Array(size + 1);
          const costs = signed[letters[length - 1]];
          let lowest = row[0] = above[0] + costs[LETTERS.length];

          for (let column = 1; column <= size; column++) {
            const letter = read[column - 1];
            row[column] = Math.min(
              above[column - 1] + costs[letter],
              above[column] + costs[LETTERS.length],
              row[column - 1] + extra[letter]
            );
            lowest = Math.min(lowest, row[column]);
          }

          endings[length] = Math.min(
            endings[length - 1] + settings.completionLetter,
            row[size] + settings.completionStart
          );

          const limit = best.length === count ? best[count - 1].cost : settings.worst;
          if (Math.min(lowest, unfinished ? endings[length] : Infinity) > limit) {
            hopeless = length;
            break;
          }
        }

        if (hopeless !== Infinity || word === text) {
          continue;
        }

        const reading = rows[letters.length][size];
        const cost = rarity + (unfinished ? Math.min(reading, endings[letters.length]) : reading);

        if (cost < (best.length === count ? best[count - 1].cost : settings.worst)) {
          best.push({ word, cost });
          best.sort((a, b) => a.cost - b.cost);
          best.length = Math.min(best.length, count);
        }
      }

      return best.map(({ word }) => word);
    }

    return { suggest };
  }

  const api = { createSuggester, LETTERS };

  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  } else {
    root.AslWords = api;
  }
})(globalThis);
