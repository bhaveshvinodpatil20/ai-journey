// The same steps as src/preprocess.py and src/gradcam.py, in the browser. Keep them in step:
// tests/test_web.py compares the two.

export const SURE = 0.95; // the same limit as in app/app.py
const STORED = 256; // training photos were stored at this size
export const SIDE = 224; // what EfficientNet-B0 takes

// In the order of src/labels.py: key, English, Hindi.
export const LABELS = [
  ["corn_gray_leaf_spot", "Corn: Gray leaf spot", "मक्का: धूसर पत्ती धब्बा"],
  ["corn_common_rust", "Corn: Common rust", "मक्का: सामान्य रतुआ"],
  ["corn_northern_leaf_blight", "Corn: Northern leaf blight", "मक्का: उत्तरी पत्ती झुलसा"],
  ["corn_healthy", "Corn: Healthy", "मक्का: स्वस्थ"],
  ["pepper_bacterial_spot", "Bell pepper: Bacterial spot", "शिमला मिर्च: जीवाणु धब्बा"],
  ["pepper_healthy", "Bell pepper: Healthy", "शिमला मिर्च: स्वस्थ"],
  ["potato_early_blight", "Potato: Early blight", "आलू: अगेती झुलसा"],
  ["potato_late_blight", "Potato: Late blight", "आलू: पछेती झुलसा"],
  ["potato_healthy", "Potato: Healthy", "आलू: स्वस्थ"],
  ["tomato_bacterial_spot", "Tomato: Bacterial spot", "टमाटर: जीवाणु धब्बा"],
  ["tomato_early_blight", "Tomato: Early blight", "टमाटर: अगेती झुलसा"],
  ["tomato_late_blight", "Tomato: Late blight", "टमाटर: पछेती झुलसा"],
  ["tomato_leaf_mold", "Tomato: Leaf mold", "टमाटर: पत्ती फफूंद"],
  ["tomato_septoria_leaf_spot", "Tomato: Septoria leaf spot", "टमाटर: सेप्टोरिया पत्ती धब्बा"],
  ["tomato_spider_mites", "Tomato: Two-spotted spider mites", "टमाटर: दो धब्बों वाली मकड़ी (माइट)"],
  ["tomato_target_spot", "Tomato: Target spot", "टमाटर: टारगेट स्पॉट (गोल धब्बा)"],
  ["tomato_yellow_leaf_curl", "Tomato: Yellow leaf curl virus", "टमाटर: पीला पत्ती मरोड़ विषाणु"],
  ["tomato_mosaic_virus", "Tomato: Mosaic virus", "टमाटर: मोज़ेक विषाणु"],
  ["tomato_healthy", "Tomato: Healthy", "टमाटर: स्वस्थ"],
].map(([key, en, hi]) => ({ key, en, hi }));

// For each of `size` new pixels: which old pixels count, and how much. This is Pillow's bilinear
// filter, which looks at every old pixel when it shrinks. `from` and `length` mark the part to keep.
function filter(size, from, length, limit) {
  const scale = length / size;
  const reach = Math.max(scale, 1);
  return Array.from({ length: size }, (_, i) => {
    const centre = from + (i + 0.5) * scale;
    const first = Math.max(0, Math.trunc(centre - reach + 0.5));
    const last = Math.min(limit, Math.trunc(centre + reach + 0.5));
    const weights = [];
    for (let k = first; k < last; k++) weights.push(Math.max(0, 1 - Math.abs((k + 0.5 - centre) / reach)));
    const total = weights.reduce((a, b) => a + b, 0);
    return { first, weights: weights.map((w) => w / total) };
  });
}

// Resize the square that starts at (left, top). `step` is 4 for RGBA, 3 for RGB; the answer is RGB.
function resize(pixels, width, height, step, left, top, length, size, whole) {
  const [columns, rows] = [filter(size, left, length, width), filter(size, top, length, height)];
  const [y0, y1] = [rows[0].first, rows[size - 1].first + rows[size - 1].weights.length];
  const Pixels = whole ? Uint8ClampedArray : Float32Array; // the first one rounds, as Pillow does
  const narrow = new Pixels((y1 - y0) * size * 3);
  for (let y = y0; y < y1; y++) {
    columns.forEach(({ first, weights }, x) => {
      for (let c = 0; c < 3; c++) {
        let sum = 0;
        for (let k = 0; k < weights.length; k++) sum += weights[k] * pixels[(y * width + first + k) * step + c];
        narrow[((y - y0) * size + x) * 3 + c] = sum;
      }
    });
  }
  const out = new Pixels(size * size * 3);
  rows.forEach(({ first, weights }, y) => {
    for (let x = 0; x < size * 3; x++) {
      let sum = 0;
      for (let k = 0; k < weights.length; k++) sum += weights[k] * narrow[(first - y0 + k) * size * 3 + x];
      out[y * size * 3 + x] = sum;
    }
  });
  return out;
}

// RGBA pixels of any photo -> the middle square as 224 x 224 x 3 numbers from 0 to 255.
export function toSquare(rgba, width, height) {
  const short = Math.min(width, height);
  const [left, top] = [Math.floor((width - short) / 2), Math.floor((height - short) / 2)];
  const stored = resize(rgba, width, height, 4, left, top, short, STORED, true);
  return resize(stored, STORED, STORED, 3, 0, 0, STORED, SIDE, false);
}

// The model wants all red values first, then green, then blue, from 0 to 1.
export function toInput(square) {
  const input = new Float32Array(square.length);
  const area = SIDE * SIDE;
  for (let i = 0; i < area; i++) {
    for (let c = 0; c < 3; c++) input[c * area + i] = square[i * 3 + c] / 255;
  }
  return input;
}

// A 7 x 7 heatmap -> 224 x 224, from 0 to 1.
export function enlarge(heat) {
  const n = Math.round(Math.sqrt(heat.length));
  const at = Array.from({ length: SIDE }, (_, i) => {
    const place = Math.min(n - 1, Math.max(0, ((i + 0.5) * n) / SIDE - 0.5));
    const low = Math.min(n - 2, Math.floor(place));
    return [low, place - low];
  });
  const out = new Float32Array(SIDE * SIDE);
  at.forEach(([row, v], y) => {
    at.forEach(([column, u], x) => {
      const i = row * n + column;
      out[y * SIDE + x] =
        (heat[i] * (1 - u) + heat[i + 1] * u) * (1 - v) + (heat[i + n] * (1 - u) + heat[i + n + 1] * u) * v;
    });
  });
  const highest = out.reduce((a, b) => Math.max(a, b), 1e-12);
  return out.map((value) => value / highest);
}

const COLORS = [[13, 8, 135], [126, 3, 168], [204, 71, 120], [248, 149, 64], [240, 249, 33]];

// Paint the heatmap over the photo. Returns RGBA pixels for a 224 x 224 canvas.
export function overlay(square, heat, strength = 0.6) {
  const out = new Uint8ClampedArray(SIDE * SIDE * 4);
  for (let i = 0; i < SIDE * SIDE; i++) {
    const place = heat[i] * (COLORS.length - 1);
    const low = Math.min(COLORS.length - 2, Math.floor(place));
    const alpha = strength * heat[i];
    for (let c = 0; c < 3; c++) {
      const paint = COLORS[low][c] + (COLORS[low + 1][c] - COLORS[low][c]) * (place - low);
      out[i * 4 + c] = Math.round(square[i * 3 + c]) * (1 - alpha) + paint * alpha;
    }
    out[i * 4 + 3] = 255;
  }
  return out;
}
