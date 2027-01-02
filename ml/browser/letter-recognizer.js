// The page's hand finder together with the earlier 24-letter classifier, as the
// page used them before the sequence model. evaluate_browser.py and
// fingerspelling_checks.py load this next to the page's own scripts.
(function (root) {
  "use strict";

  async function loadLetterRecognizer() {
    const response = await fetch("/classifier/asl-alphabet.bin");
    const classifier = root.AslClassifier.createClassifier(await response.arrayBuffer());
    const recognizer = await root.loadHandRecognizer();

    return {
      recognize(frame, options) {
        const result = recognizer.recognize(frame, options);

        if (result.status !== "hand") {
          return { ...result, letter: null, confidence: null };
        }

        const { letter, confidence } = classifier.classify(
          root.AslClassifier.normalizeLandmarks(result.world)
        );

        return { ...result, status: letter ? "recognized" : "uncertain", letter, confidence };
      }
    };
  }

  root.loadLetterRecognizer = loadLetterRecognizer;
})(globalThis);
