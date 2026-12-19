// The steps around the model, without any page: shrink the photo, sort out the boxes, count them.
// tests/test_web.py compares them with the Python code.

// In the order of src/labels.py. `points` is what one of these adds to the repair priority.
export const DAMAGE = [
  { key: "longitudinal_crack", en: "Longitudinal crack", hi: "लंबाई में दरार", points: 1, color: "#56b4e9" },
  { key: "transverse_crack", en: "Transverse crack", hi: "आड़ी दरार", points: 1, color: "#2fc79a" },
  { key: "alligator_crack", en: "Alligator crack", hi: "जालीदार दरारें", points: 2, color: "#f0e442" },
  { key: "pothole", en: "Pothole", hi: "गड्ढा", points: 3, color: "#ff8a3d" },
];

// Our own simple rule, not an engineering standard. The first level whose limit is reached counts.
export const PRIORITIES = [
  { from: 6, key: "high", en: "High", hi: "अधिक" },
  { from: 3, key: "medium", en: "Medium", hi: "मध्यम" },
  { from: 1, key: "low", en: "Low", hi: "कम" },
  { from: 0, key: "none", en: "Nothing found", hi: "कुछ नहीं मिला" },
];

// For each of `size` new pixels: which old pixels count, and how much. This is Pillow's bilinear
// filter, which looks at every old pixel when it shrinks.
function filter(size, length) {
  const scale = length / size;
  const reach = Math.max(scale, 1);
  return Array.from({ length: size }, (_, i) => {
    const centre = (i + 0.5) * scale;
    const first = Math.max(0, Math.trunc(centre - reach + 0.5));
    const last = Math.min(length, Math.trunc(centre + reach + 0.5));
    const weights = [];
    for (let k = first; k < last; k++) weights.push(Math.max(0, 1 - Math.abs((k + 0.5 - centre) / reach)));
    const total = weights.reduce((a, b) => a + b, 0);
    return { first, weights: weights.map((w) => w / total) };
  });
}

// RGBA pixels of any photo -> side x side, stretched to a square as in training. All red values
// first, then green, then blue, from 0 to 1.
export function toInput(rgba, width, height, side) {
  const [columns, rows] = [filter(side, width), filter(side, height)];
  const narrow = new Uint8ClampedArray(height * side * 3); // this type rounds, as Pillow does
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < side; x++) {
      const { first, weights } = columns[x];
      for (let c = 0; c < 3; c++) {
        let sum = 0;
        for (let k = 0; k < weights.length; k++) sum += weights[k] * rgba[(y * width + first + k) * 4 + c];
        narrow[(y * side + x) * 3 + c] = sum;
      }
    }
  }
  const input = new Float32Array(3 * side * side);
  rows.forEach(({ first, weights }, y) => {
    for (let x = 0; x < side; x++) {
      for (let c = 0; c < 3; c++) {
        let sum = 0;
        for (let k = 0; k < weights.length; k++) sum += weights[k] * narrow[((first + k) * side + x) * 3 + c];
        input[(c * side + y) * side + x] = Math.round(sum) / 255;
      }
    }
  });
  return input;
}

// Shared area of two boxes [x1, y1, x2, y2], divided by the area of both together.
export function iou(a, b) {
  const width = Math.min(a[2], b[2]) - Math.max(a[0], b[0]);
  const height = Math.min(a[3], b[3]) - Math.max(a[1], b[1]);
  if (width <= 0 || height <= 0) return 0;
  const area = (box) => (box[2] - box[0]) * (box[3] - box[1]);
  return (width * height) / (area(a) + area(b) - width * height);
}

// What the model says -> a list of {label, score, box}, best first. With `overlap` it removes boxes
// that show the same damage again (non-maximum suppression). RT-DETR doesn't need that: null.
export function toBoxes(boxes, scores, { lowest = 0.05, overlap = null } = {}) {
  const classes = DAMAGE.length;
  const found = [];
  for (let i = 0; i < scores.length; i++) {
    if (scores[i] < lowest) continue;
    const at = Math.floor(i / classes) * 4;
    found.push({ label: i % classes, score: scores[i], box: Array.from(boxes.subarray(at, at + 4)) });
  }
  found.sort((a, b) => b.score - a.score);
  if (overlap === null) return found;
  const kept = [];
  for (const one of found) {
    if (kept.every((other) => other.label !== one.label || iou(one.box, other.box) <= overlap)) kept.push(one);
  }
  return kept;
}

export function count(found) {
  return DAMAGE.map((_, label) => found.filter((one) => one.label === label).length);
}

export function priority(counts) {
  const points = counts.reduce((sum, n, label) => sum + n * DAMAGE[label].points, 0);
  return { points, ...PRIORITIES.find((level) => points >= level.from) };
}
