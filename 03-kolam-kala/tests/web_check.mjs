// Runs app/kolam.js on what test_web.py wrote, and prints what comes out.
import { readFileSync } from "node:fs";
import { enlarge, paint, randomPoint, slerp, THEMES } from "../app/kolam.js";

const { a, b, steps, picture, size } = JSON.parse(readFileSync(process.argv[2], "utf-8"));
const [from, to] = [new Float32Array(a), new Float32Array(b)];
const painted = Object.entries(THEMES).map(([key, theme]) => [key, Array.from(paint(picture, size, theme))]);
process.stdout.write(
  JSON.stringify({
    way: steps.map((t) => Array.from(slerp(from, to, t))),
    random: Array.from(randomPoint(20_000)),
    enlarged: Array.from(enlarge(picture, size)),
    themes: THEMES,
    painted: Object.fromEntries(painted),
  }),
);
