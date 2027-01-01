// JavaScript port of the landmark features and SVM in ml/asl_model.py.
// Keep the two in step: tests/classifier-parity.test.cjs compares them.
(function (root) {
  "use strict";

  const FEATURE_VERSION = "world-wrist-relative-middle-mcp-scale-padded-tinted-retry-v3";
  const MODEL_FEATURE_VERSION = "landmarks-plus-tip-distances-joint-angles-orientation-v2";
  const FORMAT_VERSION = 1;

  const LANDMARKS = 21;
  const COORDINATES = LANDMARKS * 3;
  const FEATURES = 127;

  const FINGERTIPS = [4, 8, 12, 16, 20];
  const FINGER_CHAINS = [
    [1, 2, 3, 4],
    [5, 6, 7, 8],
    [9, 10, 11, 12],
    [13, 14, 15, 16],
    [17, 18, 19, 20]
  ];
  const THUMB_TARGETS = [5, 6, 9, 10, 13, 14, 17];
  const DIRECTIONS = [[2, 4], [5, 8], [9, 12], [13, 16], [17, 20]];
  const THUMB_GAPS = [[6, 10], [10, 14], [14, 18]];

  const subtract = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const length = a => Math.sqrt(dot(a, a));
  const distance = (a, b) => length(subtract(a, b));
  const cross = (a, b) => [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0]
  ];

  function unit(a) {
    const size = Math.max(length(a), 1e-8);
    return [a[0] / size, a[1] / size, a[2] / size];
  }

  // Put the wrist at the origin and scale by the wrist-to-middle-knuckle
  // distance. Returns null when the landmarks cannot be used.
  function normalizeLandmarks(points) {
    if (
      points?.length !== LANDMARKS ||
      !points.every(({ x, y, z }) =>
        Number.isFinite(x) && Number.isFinite(y) && Number.isFinite(z)
      )
    ) {
      return null;
    }

    const vectors = points.map(({ x, y, z }) => [x, y, z]);
    const wrist = vectors[0];
    const scale = distance(vectors[9], wrist);

    if (scale < 1e-8) {
      return null;
    }

    return Float32Array.from(
      vectors.flatMap(vector => subtract(vector, wrist).map(value => value / scale))
    );
  }

  // Append fingertip spacing, joint angles, thumb placement, and palm
  // orientation to the normalized landmarks, in the order used for training.
  function modelFeatures(landmarks) {
    const points = Array.from({ length: LANDMARKS }, (_, index) => [
      landmarks[index * 3],
      landmarks[index * 3 + 1],
      landmarks[index * 3 + 2]
    ]);
    const features = [...landmarks];

    FINGERTIPS.forEach((tip, first) => {
      for (const other of FINGERTIPS.slice(first + 1)) {
        features.push(distance(points[tip], points[other]));
      }
    });

    for (const tip of FINGERTIPS) {
      features.push(length(points[tip]));
    }

    for (const chain of FINGER_CHAINS) {
      const joints = [0, ...chain].map(index => points[index]);

      for (let middle = 1; middle < joints.length - 1; middle++) {
        const before = subtract(joints[middle - 1], joints[middle]);
        const after = subtract(joints[middle + 1], joints[middle]);

        features.push(
          dot(before, after) / Math.max(length(before) * length(after), 1e-8)
        );
      }
    }

    for (const index of THUMB_TARGETS) {
      features.push(distance(points[4], points[index]));
    }

    const palmNormal = unit(cross(
      subtract(points[5], points[0]),
      subtract(points[17], points[0])
    ));

    // The sign shows whether the index and middle fingers cross (R).
    features.push(dot(palmNormal, cross(
      subtract(points[8], points[5]),
      subtract(points[12], points[9])
    )));

    for (const tip of FINGERTIPS) {
      features.push(dot(points[tip], palmNormal));
    }

    for (const [first, second] of THUMB_GAPS) {
      const middle = points[first].map((value, axis) => (value + points[second][axis]) / 2);
      features.push(distance(points[4], middle));
    }

    for (const [base, tip] of DIRECTIONS) {
      features.push(...unit(subtract(points[tip], points[base])));
    }

    features.push(...palmNormal);

    return Float32Array.from(features);
  }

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
