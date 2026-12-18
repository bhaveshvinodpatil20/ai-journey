// Everything the page does apart from running the model: random points, the way between two of them,
// and turning 64 x 64 numbers into a large coloured picture. tests/test_web.py checks this file.

export const SIDE = 64;
const [DOTS, PITCH] = [7, 9]; // the dot grid of src/kolam_gen.py

// `lines` runs from the middle of the kolam to its edge.
export const THEMES = {
  flour: { name: "Rice flour", floor: "#7a2f1d", lines: ["#fffaf0"], dots: "#fffaf0" },
  marigold: { name: "Marigold", floor: "#3d0f3f", lines: ["#ffd166", "#ff9f1c", "#f3722c"], dots: "#fff3c4" },
  peacock: { name: "Peacock", floor: "#06303f", lines: ["#7ae582", "#25a18e", "#4ea8de"], dots: "#ffd23f" },
  gulal: { name: "Gulal", floor: "#fff3e0", lines: ["#ff5d8f", "#d81159", "#8f2d56"], dots: "#218380" },
  festival: { name: "Festival", floor: "#1b1b2f", lines: ["#ffd23f", "#ff7b54", "#ee4266", "#b565d9", "#3bceac"], dots: "#ffffff" },
};

// Random numbers from the bell curve, which is what both models expect.
export function randomPoint(size, random = Math.random) {
  return Float32Array.from({ length: size }, () => {
    const far = Math.sqrt(-2 * Math.log(1 - random()));
    return far * Math.cos(2 * Math.PI * random());
  });
}

// The way from a (t = 0) to b (t = 1), as in src/weights.py: around the middle, not through it.
export function slerp(a, b, t) {
  const dot = (p, q) => p.reduce((sum, value, i) => sum + value * q[i], 0);
  const cos = dot(a, b) / Math.sqrt(dot(a, a) * dot(b, b));
  const angle = Math.acos(Math.min(0.9999, Math.max(-0.9999, cos)));
  const [from, to] = [Math.sin((1 - t) * angle), Math.sin(t * angle)].map((v) => v / Math.sin(angle));
  return a.map((value, i) => from * value + to * b[i]);
}

const rgb = (hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));

// For each of `size` new pixels: the four old pixels around it and their weights. This is the
// Catmull-Rom curve, which runs exactly through the old values, so thin lines and dots survive.
function spline(size) {
  return Array.from({ length: size }, (_, i) => {
    const place = ((i + 0.5) * SIDE) / size - 0.5;
    const first = Math.floor(place);
    const u = place - first;
    const [u2, u3] = [u * u, u * u * u];
    const weights = [2 * u2 - u3 - u, 3 * u3 - 5 * u2 + 2, 4 * u2 - 3 * u3 + u, u3 - u2];
    const near = [-1, 0, 1, 2].map((k) => Math.min(SIDE - 1, Math.max(0, first + k)));
    return { near, weights: weights.map((w) => w / 2) };
  });
}

// Numbers from 0 to 1 -> size x size numbers from 0 to 1.
export function enlarge(picture, size) {
  const at = spline(size);
  const wide = new Float32Array(SIDE * size);
  for (let y = 0; y < SIDE; y++) {
    at.forEach(({ near, weights }, x) => {
      let sum = 0;
      for (let k = 0; k < 4; k++) sum += weights[k] * picture[y * SIDE + near[k]];
      wide[y * size + x] = sum;
    });
  }
  const out = new Float32Array(size * size);
  at.forEach(({ near, weights }, y) => {
    for (let x = 0; x < size; x++) {
      let sum = 0;
      for (let k = 0; k < 4; k++) sum += weights[k] * wide[near[k] * size + x];
      out[y * size + x] = sum;
    }
  });
  return out;
}

// How far every new pixel is from the nearest dot of the grid, in old pixels, along one direction.
function toNearestDot(size) {
  return Float32Array.from({ length: size }, (_, i) => {
    const steps = (((i + 0.5) * SIDE) / size - SIDE / 2) / PITCH;
    const half = (DOTS - 1) / 2;
    return (steps - Math.min(half, Math.max(-half, Math.round(steps)))) * PITCH;
  });
}

// Numbers from 0 to 1 -> RGBA pixels for a canvas. Whatever is brighter than a half is flour, the rest
// is floor, as in src/metrics.py. We change the colours and the size, but not the shape.
export function paint(picture, size, theme) {
  const [floor, dots] = [rgb(theme.floor), rgb(theme.dots)];
  const stops = theme.lines.map(rgb);
  const large = enlarge(picture, size);
  const away = toNearestDot(size);
  const sharp = size / SIDE; // the edge of a line is about one new pixel wide
  const out = new Uint8ClampedArray(size * size * 4);
  for (let y = 0, i = 0; y < size; y++) {
    for (let x = 0; x < size; x++, i++) {
      const flour = Math.min(1, Math.max(0, (large[i] - 0.5) * sharp + 0.5));
      const isDot = away[x] ** 2 + away[y] ** 2 < 4;
      const radius = Math.min(1, Math.hypot(x + 0.5 - size / 2, y + 0.5 - size / 2) / (size * 0.6));
      const place = radius * (stops.length - 1);
      const low = Math.min(Math.max(0, stops.length - 2), Math.floor(place));
      const high = Math.min(stops.length - 1, low + 1);
      for (let c = 0; c < 3; c++) {
        const line = stops[low][c] + (stops[high][c] - stops[low][c]) * (place - low);
        out[i * 4 + c] = floor[c] + ((isDot ? dots[c] : line) - floor[c]) * flour;
      }
      out[i * 4 + 3] = 255;
    }
  }
  return out;
}
