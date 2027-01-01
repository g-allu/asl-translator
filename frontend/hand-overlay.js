// Draw the detected hand skeleton on a transparent canvas above the video.
(function (root) {
  "use strict";

  const CONNECTIONS = [
    [0, 1], [1, 2], [2, 3], [3, 4],
    [0, 5], [5, 6], [6, 7], [7, 8],
    [5, 9], [9, 10], [10, 11], [11, 12],
    [9, 13], [13, 14], [14, 15], [15, 16],
    [13, 17], [0, 17], [17, 18], [18, 19], [19, 20]
  ];

  function drawHands(canvas, hands, width, height) {
    const context = canvas.getContext("2d");

    // Resizing also clears the canvas, so do it only when the size changes.
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }

    context.clearRect(0, 0, width, height);

    const size = Math.max(width, height) / 320;

    for (const hand of hands) {
      const points = hand.map(({ x, y }) => [x * width, y * height]);

      // A dark outline keeps the lines visible on any background.
      for (const [color, lineWidth] of [["#0b1526", size * 3], ["#4ade80", size * 1.5]]) {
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

  if (typeof module !== "undefined" && module.exports) {
    module.exports = { drawHands };
  } else {
    root.drawHands = drawHands;
  }
})(globalThis);
