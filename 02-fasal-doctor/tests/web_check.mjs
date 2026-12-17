// Runs web/fasal.js on the pictures that test_web.py wrote, and prints what comes out.
import { readFileSync } from "node:fs";
import { enlarge, LABELS, overlay, SURE, toInput, toSquare } from "../web/fasal.js";

const [sizesFile, pixelsFile, heatFile] = process.argv.slice(2);
const pixels = readFileSync(pixelsFile);
const heat = new Float32Array(JSON.parse(readFileSync(heatFile, "utf-8")));
let start = 0;
const results = JSON.parse(readFileSync(sizesFile, "utf-8")).map(([width, height]) => {
  const square = toSquare(pixels.subarray(start, (start += width * height * 4)), width, height);
  return { input: Array.from(toInput(square)), painted: Array.from(overlay(square, enlarge(heat))) };
});
process.stdout.write(JSON.stringify({ labels: LABELS, sure: SURE, heat: Array.from(enlarge(heat)), results }));
