// Build editable text from the characters the sequence model reads.
// Every change can be undone, one step at a time.
(function (root) {
  "use strict";

  // A space is added when the hand was away this long. The model reads most
  // pauses as spaces itself; see reports/word-building.
  const PAUSE_MS = 1000;
  const LONGEST_HISTORY = 500;

  function createWordBuilder({ pauseMs = PAUSE_MS } = {}) {
    let text = "";
    let history = [];
    let lastSeen = null;

    function change(next) {
      if (next === text) {
        return false;
      }
      history.push(text);
      history = history.slice(-LONGEST_HISTORY);
      text = next;
      return true;
    }

    // Never starts with a space and never adds a second one.
    const space = () => text !== "" && !/\s$/.test(text) && change(`${text} `);

    // One video frame: seen tells whether a hand was visible, added is the
    // character the model read or null. Returns whether the text changed.
    function push({ time, seen, added }) {
      let changed = false;

      if (seen) {
        lastSeen = time;
      } else if (lastSeen !== null && time - lastSeen >= pauseMs) {
        lastSeen = null; // One space per pause, also after an undo.
        changed = space();
      }

      if (added === " ") {
        changed = space() || changed;
      } else if (added) {
        changed = change(text + added.toUpperCase());
      }

      return changed;
    }

    // The word being spelled, or the last one when it is finished.
    function lastWord() {
      const match = text.match(/(\S+)(\s*)$/);

      return match && { word: match[1], start: match.index, finished: match[2] !== "" };
    }

    // Replace a word from lastWord(), unless it was changed since then.
    // Letters that were signed after it stay.
    function choose(word, { word: typed, start }) {
      if (text.slice(start, start + typed.length) !== typed) {
        return false;
      }
      const rest = text.slice(start + typed.length);
      return change(text.slice(0, start) + word + (/^\s/.test(rest) ? "" : " ") + rest);
    }

    return {
      get text() { return text; },
      get canUndo() { return history.length > 0; },
      push,
      space,
      lastWord,
      choose,
      edit: next => change(String(next)),
      clear: () => change(""),
      undo() {
        if (!history.length) {
          return false;
        }
        text = history.pop();
        return true;
      },
      // Call this when a new recording starts.
      restart() {
        lastSeen = null;
      }
    };
  }

  const api = { createWordBuilder, PAUSE_MS };

  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  } else {
    root.AslWordBuilder = api;
  }
})(globalThis);
