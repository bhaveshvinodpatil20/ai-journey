// Akshar in the browser: the same preprocessing and the same CNN as src/preprocess.py and
// src/cnn.py, in plain JavaScript. tests/test_web.py checks that both give the same answers.

export const SIZE = 32;
const INNER = 28; // longest side of the character, which leaves a 2 pixel margin
export const SURE = 0.95; // below this, ask the teacher to check by eye

// Romanisation of the 46 classes, in the order of the labels in the weights file.
export const ROMAN = (
  "ka kha ga gha ṅa cha chha ja jha ña ṭa ṭha ḍa ḍha ṇa ta tha da dha na pa pha ba bha ma ya ra la " +
  "va sha ṣha sa ha kṣha tra gya 0 1 2 3 4 5 6 7 8 9"
).split(" ");

export class NoInkError extends Error {}

// ---------------------------------------------------------------- preprocessing

/** RGBA pixels (as in canvas ImageData) to grey, with the same weights as Pillow. */
export function toGray(rgba) {
  const gray = new Uint8Array(rgba.length / 4);
  for (let i = 0, j = 0; i < gray.length; i++, j += 4) {
    gray[i] = (rgba[j] * 19595 + rgba[j + 1] * 38470 + rgba[j + 2] * 7471 + 0x8000) >> 16;
  }
  return gray;
}

/** Percentile (0 to 1) of the grey levels from..to of a histogram, interpolated like NumPy. */
function percentile(hist, from, to, q) {
  let n = 0;
  for (let v = from; v <= to; v++) n += hist[v];
  const at = (k) => {
    for (let v = from, seen = 0; v <= to; v++) {
      seen += hist[v];
      if (seen > k) return v;
    }
    return to;
  };
  const position = (n - 1) * q;
  const low = at(Math.floor(position));
  return low + (at(Math.ceil(position)) - low) * (position - Math.floor(position));
}

function histogram(values) {
  const hist = new Float64Array(256);
  for (const v of values) hist[v]++;
  return hist;
}

/** The threshold that best separates ink from paper. */
function otsu(hist) {
  let count = 0;
  let sum = 0;
  for (let v = 0; v < 256; v++) {
    count += hist[v];
    sum += hist[v] * v;
  }
  let best = 0;
  let bestScore = 0;
  for (let v = 0, weight = 0, total = 0; v < 256; v++) {
    weight += hist[v];
    total += hist[v] * v;
    const rest = count - weight;
    if (weight === 0 || rest === 0) continue;
    const gap = total / weight - (sum - total) / rest;
    const score = weight * rest * gap ** 2;
    if (score > bestScore) {
      bestScore = score;
      best = v;
    }
  }
  return best;
}

const box = { support: 0.5, weight: (x) => (x > -0.5 && x <= 0.5 ? 1 : 0) };
const bicubic = {
  support: 2,
  weight: (x) => {
    x = Math.abs(x);
    if (x < 1) return (1.5 * x - 2.5) * x * x + 1;
    if (x < 2) return (((x - 5) * x + 8) * x - 4) * -0.5;
    return 0;
  },
};

/** For every output pixel: the input pixels it is made of, and their weights (as in Pillow). */
function resampling(inputs, outputs, filter) {
  const scale = inputs / outputs;
  const stretch = Math.max(scale, 1);
  const support = filter.support * stretch;
  return Array.from({ length: outputs }, (_, i) => {
    const center = (i + 0.5) * scale;
    const first = Math.max(Math.trunc(center - support + 0.5), 0);
    const last = Math.min(Math.trunc(center + support + 0.5), inputs);
    const weights = [];
    for (let x = first; x < last; x++) weights.push(filter.weight((x - center + 0.5) / stretch));
    const total = weights.reduce((a, b) => a + b, 0);
    return { first, weights: weights.map((w) => w / total) };
  });
}

function resize(image, width, height, newWidth, newHeight, filter) {
  const across = resampling(width, newWidth, filter);
  const half = new Float32Array(newWidth * height);
  for (let y = 0; y < height; y++) {
    across.forEach(({ first, weights }, x) => {
      let sum = 0;
      for (let k = 0; k < weights.length; k++) sum += image[y * width + first + k] * weights[k];
      half[y * newWidth + x] = sum;
    });
  }
  const down = resampling(height, newHeight, filter);
  const out = new Float32Array(newWidth * newHeight);
  down.forEach(({ first, weights }, y) => {
    for (let x = 0; x < newWidth; x++) {
      let sum = 0;
      for (let k = 0; k < weights.length; k++) sum += half[(first + k) * newWidth + x] * weights[k];
      out[y * newWidth + x] = sum;
    }
  });
  return out;
}

/** Python's round(): a half goes to the even number. */
function roundHalfEven(x) {
  const low = Math.floor(x);
  if (x - low !== 0.5) return Math.round(x);
  return low % 2 === 0 ? low : low + 1;
}

/** Grey picture to what the model was trained on: 32 x 32, 0 = paper, 1 = ink, centred. */
export function preprocess(gray, width, height) {
  const edge = [];
  for (let x = 0; x < width; x++) edge.push(gray[x], gray[(height - 1) * width + x]);
  for (let y = 0; y < height; y++) edge.push(gray[y * width], gray[y * width + width - 1]);
  if (percentile(histogram(edge), 0, 255, 0.5) > 127) gray = gray.map((v) => 255 - v); // dark ink

  const hist = histogram(gray);
  const darkest = hist.findIndex((n) => n > 0);
  const lightest = hist.findLastIndex((n) => n > 0);
  if (lightest - darkest < 40) throw new NoInkError("the picture looks blank");

  const threshold = otsu(hist);
  const paper = percentile(hist, 0, threshold, 0.5);
  const pen = percentile(hist, threshold + 1, 255, 0.9);
  const contrast = Math.max(pen - paper, 1);
  const ink = Float32Array.from(gray, (v) => Math.min(Math.max((v - paper) / contrast, 0), 1));

  // Crop on faint strokes too, but not on the grain of the paper. `fround` because Python compares
  // in 32 bits: 51/255 is exactly on the limit, and a pixel more or less moves the whole crop.
  const faint = Math.fround(0.2);
  let [left, right, top, bottom] = [width, -1, height, -1];
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      if (ink[y * width + x] <= faint) continue;
      left = Math.min(left, x);
      right = Math.max(right, x);
      top = Math.min(top, y);
      bottom = y;
    }
  }
  const cropWidth = right - left + 1;
  const cropHeight = bottom - top + 1;
  let crop = new Float32Array(cropWidth * cropHeight);
  for (let y = 0; y < cropHeight; y++) {
    const start = (top + y) * width + left;
    crop.set(ink.subarray(start, start + cropWidth), y * cropWidth);
  }

  const scale = INNER / Math.max(cropWidth, cropHeight);
  const w = Math.max(1, roundHalfEven(cropWidth * scale));
  const h = Math.max(1, roundHalfEven(cropHeight * scale));
  if (w !== cropWidth || h !== cropHeight) {
    crop = resize(crop, cropWidth, cropHeight, w, h, scale < 1 ? box : bicubic);
  }
  const out = new Float32Array(SIZE * SIZE);
  const y0 = Math.floor((SIZE - h) / 2);
  const x0 = Math.floor((SIZE - w) / 2);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      out[(y0 + y) * SIZE + x0 + x] = Math.min(Math.max(crop[y * w + x], 0), 1);
    }
  }
  const max = out.reduce((a, b) => Math.max(a, b), 0);
  return out.map((v) => v / max);
}

// ---------------------------------------------------------------- the network

/** Read a .safetensors file: a length, a JSON header, then plain numbers. */
function readSafetensors(buffer) {
  const headerLength = Number(new DataView(buffer).getBigUint64(0, true));
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 8, headerLength)));
  const start = 8 + headerLength;
  const tensor = (name) => {
    const { dtype, data_offsets: at } = header[name];
    if (dtype !== "F32") throw new Error(`${name} is ${dtype}, expected F32`);
    return new Float32Array(buffer.slice(start + at[0], start + at[1]));
  };
  return { metadata: header.__metadata__, tensor };
}

/** 3x3 convolution with a border of zeros, then ReLU. */
function convolve({ weight, bias }, input, inputs, side) {
  const outputs = bias.length;
  const wide = side + 2;
  const padded = new Float32Array(inputs * wide * wide);
  for (let c = 0; c < inputs; c++) {
    for (let y = 0; y < side; y++) {
      const from = (c * side + y) * side;
      padded.set(input.subarray(from, from + side), (c * wide + y + 1) * wide + 1);
    }
  }
  const output = new Float32Array(outputs * side * side);
  for (let o = 0; o < outputs; o++) {
    const out = output.subarray(o * side * side, (o + 1) * side * side).fill(bias[o]);
    for (let c = 0; c < inputs; c++) {
      const k = (o * inputs + c) * 9;
      const [a0, a1, a2, b0, b1, b2, c0, c1, c2] = weight.subarray(k, k + 9);
      for (let y = 0; y < side; y++) {
        let p = (c * wide + y) * wide;
        for (let x = 0, i = y * side; x < side; x++, i++, p++) {
          const q = p + wide;
          const r = q + wide;
          out[i] +=
            a0 * padded[p] + a1 * padded[p + 1] + a2 * padded[p + 2] +
            b0 * padded[q] + b1 * padded[q + 1] + b2 * padded[q + 2] +
            c0 * padded[r] + c1 * padded[r + 1] + c2 * padded[r + 2];
        }
      }
    }
    for (let i = 0; i < out.length; i++) if (out[i] < 0) out[i] = 0;
  }
  return output;
}

/** Keep the strongest answer of every 2x2 square. */
function maxPool(input, channels, side) {
  const half = side / 2;
  const output = new Float32Array(channels * half * half);
  for (let c = 0, i = 0; c < channels; c++) {
    for (let y = 0; y < half; y++) {
      for (let x = 0; x < half; x++, i++) {
        const p = (c * side + 2 * y) * side + 2 * x;
        output[i] = Math.max(input[p], input[p + 1], input[p + side], input[p + side + 1]);
      }
    }
  }
  return output;
}

/** Build the CNN from the bytes of model.safetensors. */
export function loadModel(buffer) {
  const { metadata, tensor } = readSafetensors(buffer);
  if (metadata.arch !== "cnn") throw new Error(`expected a cnn, got ${metadata.arch}`);
  const labels = JSON.parse(metadata.labels);

  // Batch norm only scales and shifts once training is over, so fold it into the convolution.
  const layer = (block, conv) => {
    const name = `features.${block}.${conv}`;
    const norm = `features.${block}.${conv + 1}`;
    const weight = tensor(`${name}.weight`);
    const [gain, shift] = [tensor(`${norm}.weight`), tensor(`${norm}.bias`)];
    const [mean, variance] = [tensor(`${norm}.running_mean`), tensor(`${norm}.running_var`)];
    const factor = gain.map((g, o) => g / Math.sqrt(variance[o] + 1e-5));
    const each = weight.length / gain.length;
    return {
      weight: weight.map((v, i) => v * factor[Math.floor(i / each)]),
      bias: shift.map((b, o) => b - mean[o] * factor[o]),
    };
  };
  const blocks = [0, 1, 2].map((block) => [layer(block, 0), layer(block, 3)]);
  const [headWeight, headBias] = [tensor("head.3.weight"), tensor("head.3.bias")];

  /** 32 x 32 image to one probability per class. */
  function probabilities(image) {
    let x = image;
    let side = SIZE;
    let channels = 1;
    for (const [first, second] of blocks) {
      x = convolve(first, x, channels, side);
      channels = first.bias.length;
      x = maxPool(convolve(second, x, channels, side), channels, side);
      side /= 2;
    }
    const area = side * side;
    const average = new Float32Array(channels);
    for (let i = 0; i < x.length; i++) average[Math.floor(i / area)] += x[i] / area;
    const scores = Array.from(headBias, (bias, o) =>
      average.reduce((sum, v, c) => sum + v * headWeight[o * channels + c], bias),
    );
    const top = Math.max(...scores);
    const exp = scores.map((s) => Math.exp(s - top));
    const total = exp.reduce((a, b) => a + b, 0);
    return exp.map((e) => e / total);
  }

  /** Grey picture of any size to the three most likely characters. */
  function predict(gray, width, height) {
    const p = probabilities(preprocess(gray, width, height));
    return p
      .map((confidence, i) => ({ label: labels[i], romanisation: ROMAN[i], confidence }))
      .sort((a, b) => b.confidence - a.confidence)
      .slice(0, 3);
  }
  return { labels, probabilities, predict };
}
