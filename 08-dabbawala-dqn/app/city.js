// The city of src/env.py in JavaScript, with the nearest-stop rule and the genetic algorithm.
// tests/test_web.py checks that both play a day in exactly the same way.

export const CITY = [
  "......#.....",
  "..PP..=...P.",
  "..PP..#..PP.",
  "......#..P..",
  ".P....#.....",
  ".PP...#.....",
  ".....S=..PP.",
  "......#..PP.",
  "...P..#.....",
  "..PPP.#.....",
  "...P..=.PP..",
  "......#.PP..",
];
export const SIZE = 12;
export const LUNCH = 60;
export const MAX_TIFFINS = 8;
export const [WAITING, CARRIED, DELIVERED] = [0, 1, 2];
const TILES = [...CITY.join("")];
export const STATION = TILES.indexOf("S");
const STREETS = TILES.flatMap((tile, cell) => ("#S=".includes(tile) ? [] : [cell]));
const MOVES = [[-1, 0], [1, 0], [0, -1], [0, 1]]; // up, down, left, right
const [JAMS, JAM_EVERY, JAM_TURNS, JAM_DELAY, SLIP_DELAY] = [3, 3, 0.1, 4, 5];
const DAY_ENDS = 300;
const FAR = 10_000_000;
const NEIGHBOURS = TILES.map((_, cell) => {
  const [r, c] = [Math.floor(cell / SIZE), cell % SIZE];
  return MOVES.map(([dr, dc]) =>
    r + dr >= 0 && r + dr < SIZE && c + dc >= 0 && c + dc < SIZE ? cell + dr * SIZE + dc : -1,
  );
});

// A small random number generator with a seed (mulberry32): the same seed gives the same day.
export function randomNumbers(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), a | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// The rules of make_days() in Python, but not the same random numbers. Like there, the number of
// tiffins and the rain leave the addresses, the jams and the slips of a seed alone.
export function makeDay(seed, tiffins, monsoon) {
  const random = randomNumbers(seed);
  const below = (n) => Math.floor(random() * n);
  const streets = [...STREETS];
  const stops = Array.from({ length: 2 * MAX_TIFFINS }, () => streets.splice(below(streets.length), 1)[0]);
  let jams = Array.from({ length: JAMS }, () => [1 + below(SIZE - 2), 1 + below(SIZE - 2), ...MOVES[below(4)]]);
  const all = [];
  for (let k = 0; k <= DAY_ENDS / JAM_EVERY; k++) {
    all.push(jams);
    jams = jams.map(([r, c, ...way]) => {
      if (random() < JAM_TURNS) way = MOVES[below(4)];
      const inside = (place, step) => place + step >= 1 && place + step <= SIZE - 2;
      const [dr, dc] = [inside(r, way[0]) ? way[0] : -way[0], inside(c, way[1]) ? way[1] : -way[1]];
      return [r + dr, c + dc, dr, dc];
    });
  }
  const slips = Array.from({ length: DAY_ENDS }, random);
  return { tiffins, monsoon, homes: stops.slice(0, MAX_TIFFINS), offices: stops.slice(MAX_TIFFINS), jams: all, slips };
}

export const jamsAt = (day, minute) => day.jams[Math.floor(Math.min(minute, DAY_ENDS) / JAM_EVERY)];

const inJam = (jams, cell) => {
  const [r, c] = [Math.floor(cell / SIZE), cell % SIZE];
  return jams.some(([row, column]) => Math.abs(r - row) <= 1 && Math.abs(c - column) <= 1);
};

// What it costs on average to enter each cell, in hundredths of a minute.
function cellCosts(monsoon, slow) {
  const wet = Math.round(100 * SLIP_DELAY * monsoon);
  return TILES.map((tile, cell) => (tile === "#" ? FAR : 100 + slow(cell) + (tile === "P" ? wet : 0)));
}

// The fastest time from a cell to all others, or with `towards` from all others to it.
export function travelTimes(costs, start, towards = false) {
  const times = new Int32Array(SIZE * SIZE).fill(FAR);
  times[start] = 0;
  const queue = [start];
  while (queue.length) {
    const here = queue.shift();
    for (const next of NEIGHBOURS[here]) {
      if (next < 0 || costs[next] >= FAR) continue;
      const time = times[here] + (towards ? costs[here] : costs[next]);
      if (time < times[next]) {
        times[next] = time;
        queue.push(next);
      }
    }
  }
  return times;
}

export class Simulator {
  constructor(day) {
    this.day = day;
    this.cell = STATION;
    this.clock = 0;
    this.moves = 0;
    this.status = Array.from({ length: MAX_TIFFINS }, (_, i) => (i < day.tiffins ? WAITING : DELIVERED));
    this.deliveredAt = Array(MAX_TIFFINS).fill(null);
    this.trail = [[0, STATION]]; // [minute, cell]
    this.events = []; // [minute, tiffin, new status]
  }

  get left() {
    return this.status.flatMap((status, i) => (status === DELIVERED ? [] : [i]));
  }

  costsNow() {
    const jams = jamsAt(this.day, this.clock);
    return cellCosts(this.day.monsoon, (cell) => (inJam(jams, cell) ? 100 * JAM_DELAY : 0));
  }

  nextStop(i) {
    return (this.status[i] === WAITING ? this.day.homes : this.day.offices)[i];
  }

  step(i) {
    const goal = this.nextStop(i);
    while (this.cell !== goal) {
      const costs = this.costsNow();
      const times = travelTimes(costs, goal, true);
      let [best, next] = [Infinity, -1];
      for (const cell of NEIGHBOURS[this.cell]) {
        if (cell < 0 || costs[cell] >= FAR) continue;
        if (times[cell] + costs[cell] < best) [best, next] = [times[cell] + costs[cell], cell];
      }
      const slips = TILES[next] === "P" && this.day.slips[this.moves % DAY_ENDS] < this.day.monsoon;
      const jammed = inJam(jamsAt(this.day, this.clock), next);
      this.clock += 1 + (jammed ? JAM_DELAY : 0) + (slips ? SLIP_DELAY : 0);
      this.cell = next;
      this.moves += 1;
      this.trail.push([this.clock, next]);
    }
    this.status[i] += 1;
    if (this.status[i] === DELIVERED) this.deliveredAt[i] = this.clock;
    this.events.push([this.clock, i, this.status[i]]);
  }

  // The 89 numbers for the network, as Simulator.observe() in Python makes them.
  observe() {
    const last = SIZE - 1;
    const [row, column] = [(cell) => Math.floor(cell / SIZE) / last, (cell) => (cell % SIZE) / last];
    const seen = [row(this.cell), column(this.cell), this.clock / LUNCH, this.day.monsoon, this.left.length / MAX_TIFFINS];
    for (const [r, c, dr, dc] of jamsAt(this.day, this.clock)) seen.push(r / last, c / last, dr, dc);
    const minutes = travelTimes(this.costsNow(), this.cell);
    for (let i = 0; i < MAX_TIFFINS; i++) {
      if (this.status[i] === DELIVERED) {
        seen.push(...Array(9).fill(0));
        continue;
      }
      const [home, office, stop] = [this.day.homes[i], this.day.offices[i], this.nextStop(i)];
      const apart = Math.abs(row(home) - row(office)) + Math.abs(column(home) - column(office));
      seen.push(this.status[i] === WAITING ? 1 : 0, this.status[i] === CARRIED ? 1 : 0);
      seen.push(row(stop), column(stop), row(office), column(office));
      seen.push(minutes[stop] / 2000, minutes[office] / 2000, (apart * last) / 20);
    }
    return Float32Array.from(seen);
  }
}

export function nearestStop(simulator) {
  const minutes = travelTimes(simulator.costsNow(), simulator.cell);
  return simulator.left.reduce((best, i) =>
    minutes[simulator.nextStop(i)] < minutes[simulator.nextStop(best)] ? i : best,
  );
}

// The network's favourite among the tiffins that still need him.
export const favourite = (simulator, values) =>
  simulator.left.reduce((best, i) => (values[i] > values[best] ? i : best));

// ---------------------------------------------------------------- genetic algorithm
// Genes i and i + 8 belong to tiffin i. Whichever comes first is the pick-up, the other one the
// delivery. `usual` is the delay by jams in each cell on an average day (usual_traffic.json).

export function planner(day, usual) {
  const costs = cellCosts(day.monsoon, (cell) => usual[cell]);
  const stops = [...day.homes, ...day.offices, STATION];
  const times = stops.map((stop) => {
    const all = travelTimes(costs, stop);
    return stops.map((other) => all[other] / 100);
  });
  return function fitness(order) {
    const seen = new Set();
    let [here, clock, points] = [stops.length - 1, 0, 0];
    for (const gene of order) {
      const i = gene % MAX_TIFFINS;
      const stop = seen.has(i) ? i + MAX_TIFFINS : i;
      clock += times[here][stop];
      if (seen.has(i)) points += (clock <= LUNCH ? 20 : -20) - clock;
      seen.add(i);
      here = stop;
    }
    return points / day.tiffins;
  };
}

export function crossover(mother, father, from, to) {
  const kept = new Set(mother.slice(from, to));
  const rest = father.filter((gene) => !kept.has(gene));
  return mother.map((gene, k) => (k >= from && k < to ? gene : rest.shift()));
}

export function evolve(day, usual, seed, { population = 300, generations = 150, elite = 4, mutation = 0.7 } = {}) {
  const random = randomNumbers(seed);
  const below = (n) => Math.floor(random() * n);
  const fitness = planner(day, usual);
  const scored = (order) => ({ order, score: fitness(order) });
  const genes = Array.from({ length: day.tiffins }, (_, i) => [i, i + MAX_TIFFINS]).flat();
  const shuffled = () => {
    const order = [...genes];
    for (let k = order.length - 1; k > 0; k--) {
      const other = below(k + 1);
      [order[k], order[other]] = [order[other], order[k]];
    }
    return order;
  };
  let rounds = Array.from({ length: population }, () => scored(shuffled()));
  const parent = () => {
    const asked = [0, 0, 0].map(() => rounds[below(population)]);
    return asked.reduce((best, one) => (one.score > best.score ? one : best)).order;
  };
  for (let generation = 0; generation <= generations; generation++) {
    rounds.sort((a, b) => b.score - a.score);
    if (generation === generations) break;
    const children = Array.from({ length: population - elite }, () => {
      const [from, to] = [below(genes.length + 1), below(genes.length + 1)].sort((a, b) => a - b);
      const child = crossover(parent(), parent(), from, to);
      if (random() < mutation) {
        const [a, b] = [below(child.length), below(child.length)];
        [child[a], child[b]] = [child[b], child[a]];
      }
      return scored(child);
    });
    rounds = [...rounds.slice(0, elite), ...children];
  }
  return { plan: rounds[0].order.map((gene) => gene % MAX_TIFFINS), fitness: rounds[0].score };
}
