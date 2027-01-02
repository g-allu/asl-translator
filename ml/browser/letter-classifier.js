// JavaScript port of the 24-letter SVM in ml/asl_model.py. The page used it until
// the sequence model replaced it. It stays here so that the earlier browser
// measurements in reports/ can be repeated, and tests keep it in step with Python.
(function (root) {
  "use strict";

  const { normalizeLandmarks, modelFeatures } =
    typeof module !== "undefined" && module.exports
      ? require("../../frontend/hand-features.js")
      : root.AslHandFeatures;

  const FEATURE_VERSION = "world-wrist-relative-middle-mcp-scale-padded-tinted-retry-v3";
  const MODEL_FEATURE_VERSION = "landmarks-plus-tip-distances-joint-angles-orientation-v2";
  const FORMAT_VERSION = 1;

  const COORDINATES = 21 * 3;
  const FEATURES = 127;

  function readModel(buffer) {
    const view = new DataView(buffer);

    if (buffer.byteLength < 8 || view.getUint32(0, false) !== 0x41534c4d) {
      throw new Error("The file is not an ASL model.");
    }

    const headerLength = view.getUint32(4, true);
    const header = JSON.parse(
      new TextDecoder().decode(new Uint8Array(buffer, 8, headerLength))
    );

    if (
      header.format !== FORMAT_VERSION ||
      header.featureVersion !== FEATURE_VERSION ||
      header.modelFeatureVersion !== MODEL_FEATURE_VERSION
    ) {
      throw new Error("The ASL model was exported for a different feature version.");
    }

    const vectors = header.supportCounts.reduce((total, count) => total + count, 0);
    const stored = COORDINATES - 3;
    const coefficientCount = (header.letters.length - 1) * vectors;
    const landmarksAt = 8 + headerLength;
    const coefficientsAt = landmarksAt + vectors * stored * 4;

    if (buffer.byteLength !== coefficientsAt + coefficientCount * 4) {
      throw new Error("The ASL model file is incomplete.");
    }

    // Typed arrays read little-endian data on every platform browsers support.
    return {
      header,
      vectors,
      landmarks: new Float32Array(buffer, landmarksAt, vectors * stored),
      coefficients: new Float32Array(buffer, coefficientsAt, coefficientCount)
    };
  }

  // Combine one-against-one probabilities into one probability per letter.
  // This is LIBSVM's multiclass_probability (Wu, Lin, and Weng, method 2).
  function coupleProbabilities(pairwise, classes) {
    const limit = 0.005 / classes;
    const q = Array.from({ length: classes }, () => new Float64Array(classes));
    const qp = new Float64Array(classes);
    const p = new Float64Array(classes).fill(1 / classes);

    for (let t = 0; t < classes; t++) {
      for (let j = 0; j < classes; j++) {
        if (j !== t) {
          q[t][t] += pairwise[j][t] * pairwise[j][t];
          q[t][j] = -pairwise[j][t] * pairwise[t][j];
        }
      }
    }

    for (let iteration = 0; iteration < Math.max(100, classes); iteration++) {
      let pqp = 0;

      for (let t = 0; t < classes; t++) {
        qp[t] = 0;
        for (let j = 0; j < classes; j++) {
          qp[t] += q[t][j] * p[j];
        }
        pqp += p[t] * qp[t];
      }

      if (qp.every(value => Math.abs(value - pqp) < limit)) {
        break;
      }

      for (let t = 0; t < classes; t++) {
        const change = (pqp - qp[t]) / q[t][t];

        p[t] += change;
        pqp = (pqp + change * (change * q[t][t] + 2 * qp[t])) / (1 + change) / (1 + change);

        for (let j = 0; j < classes; j++) {
          qp[j] = (qp[j] + change * q[t][j]) / (1 + change);
          p[j] /= 1 + change;
        }
      }
    }

    return p;
  }

  function createClassifier(buffer) {
    const { header, vectors, landmarks, coefficients } = readModel(buffer);
    const { letters, threshold, gamma, mean, scale, intercept, probA, probB } = header;
    const classes = letters.length;
    const starts = [0];

    for (const count of header.supportCounts) {
      starts.push(starts.at(-1) + count);
    }

    // Rebuild the scaled inputs of every support vector once, at load time.
    const support = new Float32Array(vectors * FEATURES);
    const stored = COORDINATES - 3;
    const unpacked = new Float64Array(COORDINATES);

    for (let vector = 0; vector < vectors; vector++) {
      for (let index = 0; index < stored; index++) {
        unpacked[index + 3] = landmarks[vector * stored + index];
      }
      const features = modelFeatures(unpacked);
      for (let index = 0; index < FEATURES; index++) {
        support[vector * FEATURES + index] = (features[index] - mean[index]) / scale[index];
      }
    }

    const input = new Float64Array(FEATURES);
    const kernel = new Float64Array(vectors);

    function predictProbabilities(normalized) {
      const features = modelFeatures(normalized);

      for (let index = 0; index < FEATURES; index++) {
        input[index] = (features[index] - mean[index]) / scale[index];
      }

      for (let vector = 0; vector < vectors; vector++) {
        const offset = vector * FEATURES;
        let squared = 0;

        for (let index = 0; index < FEATURES; index++) {
          const difference = input[index] - support[offset + index];
          squared += difference * difference;
        }
        kernel[vector] = Math.exp(-gamma * squared);
      }

      const pairwise = Array.from({ length: classes }, () => new Float64Array(classes));
      let pair = 0;

      for (let i = 0; i < classes; i++) {
        for (let j = i + 1; j < classes; j++) {
          let decision = intercept[pair];

          for (let vector = starts[i]; vector < starts[i + 1]; vector++) {
            decision += coefficients[(j - 1) * vectors + vector] * kernel[vector];
          }
          for (let vector = starts[j]; vector < starts[j + 1]; vector++) {
            decision += coefficients[i * vectors + vector] * kernel[vector];
          }

          const probability = 1 / (1 + Math.exp(decision * probA[pair] + probB[pair]));

          pairwise[i][j] = Math.min(Math.max(probability, 1e-7), 1 - 1e-7);
          pairwise[j][i] = 1 - pairwise[i][j];
          pair++;
        }
      }

      return coupleProbabilities(pairwise, classes);
    }

    // letter is null when the best candidate does not reach the threshold.
    function classify(normalized) {
      const probabilities = predictProbabilities(normalized);
      const confidence = Math.max(...probabilities);
      const candidate = letters[probabilities.indexOf(confidence)];

      return {
        letter: confidence >= threshold ? candidate : null,
        candidate,
        confidence,
        probabilities
      };
    }

    return {
      letters,
      threshold,
      retryPadding: header.retryPadding,
      retryTint: header.retryTint,
      classify
    };
  }

  const api = { normalizeLandmarks, modelFeatures, createClassifier };

  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  } else {
    root.AslClassifier = api;
  }
})(globalThis);
