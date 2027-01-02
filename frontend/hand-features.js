// Turn 21 hand points into the shape features that the sequence model reads.
// JavaScript port of normalize_landmarks and model_features in ml/asl_model.py.
// Keep the two in step: tests/classifier-parity.test.cjs compares them.
(function (root) {
  "use strict";

  const LANDMARKS = 21;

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

  const api = { normalizeLandmarks, modelFeatures };

  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  } else {
    root.AslHandFeatures = api;
  }
})(globalThis);
