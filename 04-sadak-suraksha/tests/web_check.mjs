// Runs app/sadak.js on the numbers that test_web.py wrote, and prints what comes out.
import { readFileSync } from "node:fs";
import { count, DAMAGE, priority, toBoxes, toInput } from "../app/sadak.js";

const [folder] = process.argv.slice(2);
const read = (name) => JSON.parse(readFileSync(`${folder}/${name}`, "utf-8"));
const pixels = readFileSync(`${folder}/pixels.bin`);
let start = 0;
const inputs = read("sizes.json").map(([width, height]) =>
  Array.from(toInput(pixels.subarray(start, (start += width * height * 4)), width, height, 160)),
);
const { boxes, scores, overlap } = read("boxes.json");
const numbers = [new Float32Array(boxes.flat()), new Float32Array(scores.flat())];
process.stdout.write(
  JSON.stringify({
    damage: DAMAGE,
    inputs,
    all: toBoxes(...numbers, { lowest: 0.3 }),
    kept: toBoxes(...numbers, { lowest: 0.3, overlap }),
    priorities: read("counts.json").map(priority),
    counted: count(toBoxes(...numbers, { lowest: 0.3 })),
  }),
);
