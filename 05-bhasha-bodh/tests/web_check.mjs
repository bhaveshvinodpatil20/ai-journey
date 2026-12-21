// Runs app/bhasha.js on what test_web.py wrote, and prints what comes out.
import { readFileSync } from "node:fs";
import { best, clean, pieceNumbers, toIndex, wordNumbers } from "../app/bhasha.js";

const { texts, words, pieces, scores } = JSON.parse(readFileSync(process.argv[2], "utf-8"));
const [wordIndex, pieceIndex] = [toIndex(words), toIndex(pieces)];
process.stdout.write(
  JSON.stringify({
    clean: texts.map(clean),
    words: texts.map((text) => wordNumbers(text, wordIndex)),
    pieces: texts.map((text) => pieceNumbers(text, pieceIndex)),
    best: best(scores),
  }),
);
