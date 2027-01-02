// Read spelled letters from hand landmarks, one video frame at a time.
// JavaScript port of ml/sequence_model.py. Keep the two in step:
// tests/sequence-parity.test.cjs compares them.
//
//   const reader = AslSequence.createSequenceReader(await file.arrayBuffer());
//   const { added } = reader.push({ time, world, image, aspect });
//
// Push every frame, also those without a hand (world: null). Letters appear
// while the hand moves on, so a pause needs frames too.
(function (root) {
  "use strict";

  const { normalizeLandmarks, modelFeatures } =
    typeof module !== "undefined" && module.exports
      ? require("./hand-features.js")
      : root.AslHandFeatures;

  const FORMAT_VERSION = 1;
  const FEATURE_VERSION = "page-hand-shape-motion-gap-v1";

  const FRAME_MS = 1000 / 15;
  const LONGEST_GAP_MS = 1000;
  const MOTION_LIMIT = 3;
  const STEP_LIMIT = 4;
  const PALM = [0, 5, 9, 13, 17];
  const SHAPE_FEATURES = 124;
  const MOVEMENT = SHAPE_FEATURES;
  const SEEN = SHAPE_FEATURES + 3;
  const STEP = SHAPE_FEATURES + 4;
  const INPUTS = SHAPE_FEATURES + 5;

  const clamp = (value, low, high) => Math.min(Math.max(value, low), high);
  const sigmoid = value => 1 / (1 + Math.exp(-value));
  const silu = value => value * sigmoid(value);

  function readModel(buffer) {
    const view = new DataView(buffer);

    if (buffer.byteLength < 8 || view.getUint32(0, false) !== 0x41534c53) {
      throw new Error("The file is not an ASL sequence model.");
    }

    const headerLength = view.getUint32(4, true);
    const header = JSON.parse(
      new TextDecoder().decode(new Uint8Array(buffer, 8, headerLength))
    );

    if (header.format !== FORMAT_VERSION || header.featureVersion !== FEATURE_VERSION) {
      throw new Error("The ASL sequence model was exported for a different feature version.");
    }

    const size = ({ shape }) => shape.reduce((product, length) => product * length, 1);
    const entries = Object.entries(header.tensors);
    const smallCount = entries.reduce(
      (total, [, entry]) => total + (entry.type === "int8" ? size(entry) : 0), 0
    );
    const floatsAt = 8 + headerLength;
    const smallAt = floatsAt + header.floats * 4;

    if (buffer.byteLength !== smallAt + smallCount) {
      throw new Error("The ASL sequence model file is incomplete.");
    }

    const floats = new Float32Array(buffer, floatsAt, header.floats);
    const small = new Int8Array(buffer, smallAt, smallCount);
    const tensors = {};

    for (const [name, entry] of entries) {
      const count = size(entry);

      if (entry.type === "float32") {
        tensors[name] = floats.slice(entry.offset, entry.offset + count);
        continue;
      }

      const rows = entry.shape[0];
      const rowSize = count / rows;
      const values = new Float32Array(count);

      for (let row = 0; row < rows; row++) {
        const scale = floats[entry.scale + row];
        for (let column = 0; column < rowSize; column++) {
          const at = row * rowSize + column;
          values[at] = small[entry.offset + at] * scale;
        }
      }
      tensors[name] = values;
    }

    return { header, tensors };
  }

  // Root mean square distance of x and y from their center, without the mean.
  function spread(points) {
    let meanX = 0;
    let meanY = 0;

    for (const [x, y] of points) {
      meanX += x / points.length;
      meanY += y / points.length;
    }

    return Math.sqrt(points.reduce(
      (total, [x, y]) => total + (x - meanX) ** 2 + (y - meanY) ** 2, 0
    ));
  }

  // Palm center in image heights, and the log of the palm length.
  function handPosition(shape, image, aspect) {
    const flat = image.map(({ x, y }) => [x * aspect, y]);
    const hand = Array.from({ length: 21 }, (_, index) => [shape[index * 3], shape[index * 3 + 1]]);
    const mean = axis => PALM.reduce((total, index) => total + flat[index][axis], 0) / PALM.length;
    const size = spread(flat) / Math.max(spread(hand), 1e-8);

    return [mean(0), mean(1), Math.log(Math.max(size, 1e-8))];
  }

  // Turns landmarks into network inputs. Remembers where the hand was last seen.
  function createInputBuilder() {
    let lastTime = null;
    let seenAt = null;
    let seenPosition = null;

    return function build({ time, world, image, aspect }) {
      const inputs = new Float32Array(INPUTS);
      const step = lastTime === null ? 1 : (time - lastTime) / FRAME_MS;

      lastTime = time;
      inputs[STEP] = clamp(step, 0, STEP_LIMIT);

      const shape = world ? normalizeLandmarks(world) : null;

      if (!shape) {
        return inputs;
      }

      inputs.set(modelFeatures(shape).subarray(3), 0);
      inputs[SEEN] = 1;

      const position = handPosition(shape, image, aspect);
      const elapsed = time - seenAt;

      if (seenPosition && elapsed <= LONGEST_GAP_MS) {
        const size = Math.exp((position[2] + seenPosition[2]) / 2);
        const steps = Math.max(elapsed, 1) / FRAME_MS;

        for (let axis = 0; axis < 3; axis++) {
          const change = (position[axis] - seenPosition[axis]) / (axis < 2 ? size : 1);
          inputs[MOVEMENT + axis] = clamp(change / steps, -MOTION_LIMIT, MOTION_LIMIT);
        }
      }

      seenAt = time;
      seenPosition = position;
      return inputs;
    };
  }

  function createNetwork({ header, tensors }) {
    const { width, kernel, convLayers, recurrentLayers, characters } = header;
    const classes = characters.length + 1;

    // output = weight * input + bias, for a weight matrix stored row by row.
    function linear(name, input, output) {
      const weight = tensors[`${name}.weight`];
      const bias = tensors[`${name}.bias`];
      multiply(weight, bias, input, output);
    }

    function multiply(weight, bias, input, output) {
      const columns = input.length;

      for (let row = 0, at = 0; row < output.length; row++) {
        let total = bias[row];
        for (let column = 0; column < columns; column++, at++) {
          total += weight[at] * input[column];
        }
        output[row] = total;
      }
    }

    function normalize(name, input, output) {
      const weight = tensors[`${name}.weight`];
      const bias = tensors[`${name}.bias`];
      let mean = 0;
      let variance = 0;

      for (let index = 0; index < width; index++) {
        mean += input[index] / width;
      }
      for (let index = 0; index < width; index++) {
        variance += (input[index] - mean) ** 2 / width;
      }

      const scale = 1 / Math.sqrt(variance + 1e-5);

      for (let index = 0; index < width; index++) {
        output[index] = (input[index] - mean) * scale * weight[index] + bias[index];
      }
    }

    function convLayer(name) {
      const history = new Float32Array(width * kernel);
      const normalized = new Float32Array(width);
      const mixed = new Float32Array(width);
      const expanded = new Float32Array(2 * width);
      const projected = new Float32Array(width);
      const weight = tensors[`${name}.depthwise.weight`];
      const bias = tensors[`${name}.depthwise.bias`];
      let newest = 0;

      return {
        reset() {
          history.fill(0);
          newest = 0;
        },
        run(x) {
          normalize(`${name}.norm`, x, normalized);
          newest = (newest + 1) % kernel;
          history.set(normalized, newest * width);

          for (let channel = 0; channel < width; channel++) {
            let total = bias[channel];
            for (let step = 0; step < kernel; step++) {
              // The last weight belongs to the newest frame.
              const row = (newest + 1 + step) % kernel;
              total += weight[channel * kernel + step] * history[row * width + channel];
            }
            mixed[channel] = total;
          }

          linear(`${name}.expand`, mixed, expanded);
          for (let index = 0; index < expanded.length; index++) {
            expanded[index] = silu(expanded[index]);
          }
          linear(`${name}.project`, expanded, projected);
          for (let index = 0; index < width; index++) {
            x[index] += projected[index];
          }
        }
      };
    }

    // PyTorch's GRU: the reset gate applies after the matrix product.
    function recurrentLayer(name) {
      const hidden = new Float32Array(width);
      const normalized = new Float32Array(width);
      const fromInput = new Float32Array(3 * width);
      const fromHidden = new Float32Array(3 * width);
      const inputWeight = tensors[`${name}.gru.weight_ih_l0`];
      const inputBias = tensors[`${name}.gru.bias_ih_l0`];
      const hiddenWeight = tensors[`${name}.gru.weight_hh_l0`];
      const hiddenBias = tensors[`${name}.gru.bias_hh_l0`];

      return {
        reset() {
          hidden.fill(0);
        },
        run(x) {
          normalize(`${name}.norm`, x, normalized);
          multiply(inputWeight, inputBias, normalized, fromInput);
          multiply(hiddenWeight, hiddenBias, hidden, fromHidden);

          for (let index = 0; index < width; index++) {
            const reset = sigmoid(fromInput[index] + fromHidden[index]);
            const update = sigmoid(fromInput[width + index] + fromHidden[width + index]);
            const fresh = Math.tanh(
              fromInput[2 * width + index] + reset * fromHidden[2 * width + index]
            );

            hidden[index] = (1 - update) * fresh + update * hidden[index];
            x[index] += hidden[index];
          }
        }
      };
    }

    const layers = [
      ...Array.from({ length: convLayers }, (_, index) => convLayer(`blocks.${index}`)),
      ...Array.from({ length: recurrentLayers }, (_, index) => recurrentLayer(`blocks.${convLayers + index}`))
    ];
    const scaled = new Float32Array(INPUTS);
    const state = new Float32Array(width);
    const normalized = new Float32Array(width);
    const logits = new Float32Array(classes);

    return {
      reset() {
        layers.forEach(layer => layer.reset());
      },
      // Returns log probabilities: blank first, then one per character.
      run(inputs) {
        const seen = inputs[SEEN];

        for (let index = 0; index < SEEN; index++) {
          scaled[index] = (inputs[index] - tensors.mean[index]) / tensors.scale[index] * seen;
        }
        scaled[SEEN] = seen;
        scaled[STEP] = inputs[STEP];

        linear("embed", scaled, state);
        for (let index = 0; index < width; index++) {
          state[index] = silu(state[index]);
        }
        layers.forEach(layer => layer.run(state));
        normalize("norm", state, normalized);
        linear("output", normalized, logits);

        const largest = Math.max(...logits);
        const total = Math.log(logits.reduce((sum, value) => sum + Math.exp(value - largest), 0));
        return logits.map(value => value - largest - total);
      }
    };
  }

  // allowed limits the characters that can appear, for example to "a" to "z".
  function createSequenceReader(buffer, { allowed = null } = {}) {
    const model = readModel(buffer);
    const { characters } = model.header;
    const network = createNetwork(model);
    const classes = [0];
    let build = createInputBuilder();
    let previous = 0;

    for (let index = 0; index < characters.length; index++) {
      if (!allowed || allowed.includes(characters[index])) {
        classes.push(index + 1);
      }
    }

    // world is 21 points in meters or null, image the same points from 0 to 1,
    // aspect the frame's width divided by its height, and time in milliseconds.
    // added is the new character, or null when nothing new was signed.
    function push(frame) {
      const logProbabilities = network.run(build(frame));
      let best = 0;

      for (const index of classes) {
        if (logProbabilities[index] > logProbabilities[best]) {
          best = index;
        }
      }

      const added = best !== 0 && best !== previous ? characters[best - 1] : null;
      previous = best;

      return { added, confidence: Math.exp(logProbabilities[best]), logProbabilities };
    }

    return {
      characters,
      push,
      // Call this when the camera starts again.
      reset() {
        network.reset();
        build = createInputBuilder();
        previous = 0;
      }
    };
  }

  const api = { createInputBuilder, createSequenceReader };

  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  } else {
    root.AslSequence = api;
  }
})(globalThis);
