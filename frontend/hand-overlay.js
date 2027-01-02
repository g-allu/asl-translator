// Draw hands from their 21 points on a transparent canvas.
(function (root) {
  "use strict";

  const CONNECTIONS = [
    [0, 1], [1, 2], [2, 3], [3, 4],
    [0, 5], [5, 6], [6, 7], [7, 8],
    [5, 9], [9, 10], [10, 11], [11, 12],
    [9, 13], [13, 14], [14, 15], [15, 16],
    [13, 17], [0, 17], [17, 18], [18, 19], [19, 20]
  ];
  const PALM = [0, 1, 5, 9, 13, 17];
  const FINGERS = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20]];
  const BACKDROP = "#1b38b0";
  const BONE = "#ffc933";

  function clear(canvas, width, height) {
    const context = canvas.getContext("2d");

    // Resizing also clears the canvas, so do it only when the size changes.
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }

    context.clearRect(0, 0, width, height);
    return context;
  }

  // A thin skeleton above the camera video. Points go from 0 to 1.
  function drawHands(canvas, hands, width, height) {
    const context = clear(canvas, width, height);
    const size = Math.max(width, height) / 320;

    for (const hand of hands) {
      const points = hand.map(({ x, y }) => [x * width, y * height]);

      // A dark outline keeps the lines visible on any background.
      for (const [color, lineWidth] of [["#0b1540", size * 3.4], [BONE, size * 1.7]]) {
        context.strokeStyle = color;
        context.lineWidth = lineWidth;
        context.lineCap = "round";
        context.beginPath();

        for (const [from, to] of CONNECTIONS) {
          context.moveTo(...points[from]);
          context.lineTo(...points[to]);
        }

        context.stroke();
      }

      context.fillStyle = "#ffffff";

      for (const [x, y] of points) {
        context.beginPath();
        context.arc(x, y, size * 1.6, 0, Math.PI * 2);
        context.fill();
      }
    }
  }

  // The part of the picture that holds the hand during a whole recording, in image
  // heights: [left, top, width, height] with the given proportions. The outermost
  // tenth is left out, because hands rise into view and drop away.
  function handArea(hands, aspect, proportions, margin = 0.1) {
    const sorted = values => values.sort((a, b) => a - b);
    const low = values => sorted(values)[Math.floor(hands.length * 0.1)];
    const high = values => sorted(values)[Math.ceil(hands.length * 0.9) - 1];
    const across = hands.map(hand => hand.map(({ x }) => x * aspect));
    const down = hands.map(hand => hand.map(({ y }) => y));
    const left = low(across.map(values => Math.min(...values)));
    const right = high(across.map(values => Math.max(...values)));
    const top = low(down.map(values => Math.min(...values)));
    const bottom = high(down.map(values => Math.max(...values)));
    const height = Math.max(bottom - top, (right - left) / proportions) * (1 + 2 * margin);

    return [
      (left + right) / 2 - height * proportions / 2, (top + bottom) / 2 - height / 2,
      height * proportions, height
    ];
  }

  // A solid hand without any video, for the samples. Fingers that are farther away
  // are drawn first, and a gap in the backdrop color keeps folded fingers apart.
  function drawSolidHand(canvas, hand, { aspect, area, width, height, depth }) {
    const context = clear(canvas, width, height);

    if (!hand) {
      return;
    }

    const [left, top, , areaHeight] = area;
    const scale = height / areaHeight;
    const points = hand.map(({ x, y }) => [(x * aspect - left) * scale, (y - top) * scale]);
    const palm = Math.max(
      Math.hypot(points[9][0] - points[0][0], points[9][1] - points[0][1]),
      1.3 * Math.hypot(points[5][0] - points[17][0], points[5][1] - points[17][1])
    );
    const mean = finger => finger.reduce((total, index) => total + depth[index].z, 0) / finger.length;
    const parts = [
      { line: PALM, closed: true, width: palm * 0.3, z: mean(PALM) },
      ...FINGERS.map((line, index) => ({
        line, closed: false, width: palm * (index === 0 || index === 4 ? 0.19 : 0.215), z: mean(line)
      }))
    ].sort((a, b) => b.z - a.z);

    context.lineCap = context.lineJoin = "round";

    for (const { line, closed, width: lineWidth } of parts) {
      // The gap starts at the second joint, so a finger stays joined to the palm.
      for (const [color, extra, path] of [
        [BACKDROP, palm * 0.07, closed ? line : line.slice(1)], [BONE, 0, line]
      ]) {
        context.beginPath();
        path.forEach((index, at) => context[at ? "lineTo" : "moveTo"](...points[index]));
        if (closed) {
          context.closePath();
        }
        context.strokeStyle = context.fillStyle = color;
        context.lineWidth = lineWidth + extra;
        if (closed) {
          context.fill();
        }
        context.stroke();
      }
    }

    context.strokeStyle = context.fillStyle = BACKDROP;
    context.lineWidth = Math.max(1, palm * 0.022);
    context.beginPath();
    for (const [from, to] of CONNECTIONS) {
      context.moveTo(...points[from]);
      context.lineTo(...points[to]);
    }
    context.stroke();
    for (const [x, y] of points) {
      context.beginPath();
      context.arc(x, y, palm * 0.04, 0, Math.PI * 2);
      context.fill();
    }
  }

  const api = { drawHands, drawSolidHand, handArea };

  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  } else {
    root.AslHandDrawing = api;
  }
})(globalThis);
