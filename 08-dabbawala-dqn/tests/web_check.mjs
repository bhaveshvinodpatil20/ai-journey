// Plays the days that test_web.py wrote with app/city.js, and prints what happened.
import { readFileSync } from "node:fs";
import { CITY, Simulator, crossover, evolve, makeDay, nearestStop, planner } from "../app/city.js";

const { days, usual, orders } = JSON.parse(readFileSync(process.argv[2], "utf-8"));

function play(day, choose) {
  const simulator = new Simulator(day);
  const seen = [];
  while (simulator.left.length) {
    seen.push([...simulator.observe()]);
    simulator.step(choose(simulator));
  }
  return { trail: simulator.trail, deliveredAt: simulator.deliveredAt, seen };
}

process.stdout.write(
  JSON.stringify({
    city: CITY,
    nearest: days.map((day) => play(day, nearestStop)),
    last: days.map((day) => play(day, (simulator) => simulator.left.at(-1))),
    fitness: days.map((day, k) => planner(day, usual)(orders[k])),
    evolved: days.map((day, k) => evolve(day, usual, k)),
    child: crossover([0, 1, 2, 3, 4], [4, 3, 2, 1, 0], 2, 4),
    own: [1, 1, 2].map((seed) => makeDay(seed, 8, 0.1)),
  }),
);
