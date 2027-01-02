// Count, copy, and download the text in #transcript.
(function () {
  "use strict";

  const plural = (count, name) => `${count} ${name}${count === 1 ? "" : "s"}`;

  function getStatistics(text) {
    return {
      characters: text.length,
      words: text.trim() ? text.trim().split(/\s+/).length : 0
    };
  }

  async function copyTranscript(text, clipboard) {
    if (!text.trim()) {
      throw new Error("There is no text to copy.");
    }
    if (typeof clipboard?.writeText !== "function") {
      throw new Error("Clipboard access is unavailable.");
    }
    await clipboard.writeText(text);
  }

  function downloadTranscript(text, env) {
    if (!text.trim()) {
      throw new Error("There is no text to download.");
    }

    const blob = new env.Blob([text], { type: "text/plain;charset=utf-8" });
    const url = env.URL.createObjectURL(blob);
    let link;

    try {
      link = env.document.createElement("a");
      link.href = url;
      link.download = "asl-transcript.txt";
      link.style.display = "none";
      env.document.body.appendChild(link);
      link.click();
    } finally {
      link?.remove();
      env.setTimeout(() => env.URL.revokeObjectURL(url), 1000);
    }
  }

  // Returns update(), which the page calls whenever the text changes.
  function initializeExport(env) {
    const find = id => env.document.getElementById(id);
    const transcript = find("transcript");
    const copy = find("copyTranscript");
    const download = find("downloadTranscript");
    const count = find("transcriptCount");
    const status = find("transcriptStatus");
    let operation = 0;

    function update() {
      const text = transcript.value;
      const { characters, words } = getStatistics(text);

      operation++;
      copy.disabled = download.disabled = !text.trim();
      count.textContent = `${plural(characters, "character")}, ${plural(words, "word")}`;
    }

    copy.addEventListener("click", async () => {
      const current = ++operation;
      let message = "Text copied";

      try {
        await copyTranscript(transcript.value, env.navigator.clipboard);
      } catch {
        message = "The browser did not allow copying. Select the text and copy it yourself.";
      }
      // The text may have changed while the browser asked for permission.
      if (current === operation) {
        status.textContent = message;
      }
    });

    download.addEventListener("click", () => {
      operation++;
      try {
        downloadTranscript(transcript.value, env);
        status.textContent = "Text file downloaded";
      } catch {
        status.textContent = "The browser did not allow the download. Copy the text instead.";
      }
    });

    update();
    return update;
  }

  if (typeof module !== "undefined" && module.exports) {
    module.exports = { getStatistics, copyTranscript, downloadTranscript, initializeExport };
  } else {
    globalThis.AslExport = { initializeExport };
  }
})();
