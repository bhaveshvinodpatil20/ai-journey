// Used by test_web.py: node web_check.mjs <weights> <pictures.json> <pictures.bin>
// Prints, for each grey picture, what the browser code makes of it.
import { readFileSync } from "node:fs";
import { loadModel, preprocess, ROMAN, SURE } from "../web/akshar.js";

const [weights, sizes, pixels] = process.argv.slice(2);
const bytes = readFileSync(weights);
const model = loadModel(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.length));
const data = new Uint8Array(readFileSync(pixels));
let at = 0;
const results = JSON.parse(readFileSync(sizes)).map(([width, height]) => {
  const gray = data.slice(at, (at += width * height));
  const image = preprocess(gray, width, height);
  return { image: Array.from(image), probs: model.probabilities(image) };
});
console.log(JSON.stringify({ labels: model.labels, roman: ROMAN, sure: SURE, results }));
