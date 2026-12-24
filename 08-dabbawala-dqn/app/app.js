// The page: choose a day and an agent, watch the round. The rules of the city are in city.js.
import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.wasm.bundle.min.mjs";
import {
  CITY, DELIVERED, LUNCH, SIZE, STATION, Simulator, evolve, favourite, jamsAt, makeDay, nearestStop,
} from "./city.js";

// To roll back, set VERSION to the last good tag. `?local` takes the model from ../outputs, for
// which the server has to start one folder higher.
const VERSION = "v0.1.0";
const LOCAL = new URLSearchParams(location.search).has("local");
const MODEL = LOCAL
  ? "../outputs/dabbawala-dqn/model.onnx"
  : `https://huggingface.co/ai-journey-india/dabbawala-dqn/resolve/${VERSION}/model.onnx`;
const NAMES = { nearest: "Nearest stop", ga: "Genetic", dqn: "DQN" };
const MINUTES_PER_SECOND = 7;

ort.env.wasm.numThreads = 1; // more threads need special headers
ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";

const $ = (id) => document.getElementById(id);
const calm = matchMedia("(prefers-reduced-motion: reduce)");
const chosen = (name) => document.querySelector(`input[name=${name}]:checked`).value;
let [session, usual, day, rounds, seed, playing] = [null, null, null, {}, 0, 0];

// ------------------------------------------------------------------------------ the map

function shape(tag, attributes, text = "") {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  node.textContent = text;
  return node;
}
const middle = (cell) => [(cell % SIZE) + 0.5, Math.floor(cell / SIZE) + 0.5];
const layers = Object.fromEntries(
  ["ground", "jams", "route", "stops", "man"].map((name) => [name, shape("g", {})]),
);
$("map").append(...Object.values(layers));

CITY.forEach((row, r) =>
  [...row].forEach((tile, c) => {
    const color = { "#": "--rail", "=": "--bridge", P: "--wet" }[tile] ?? "--street";
    const look = { style: `fill:var(${color});stroke:var(--grid)`, "stroke-width": 0.03 };
    layers.ground.append(shape("rect", { x: c, y: r, width: 1, height: 1, ...look }));
  }),
);
const [sx, sy] = middle(STATION);
layers.ground.append(shape("text", { x: sx, y: sy + 0.27, "font-size": 0.75, "text-anchor": "middle" }, "🚉"));
const line = shape("polyline", {
  style: "fill:none;stroke:var(--route);opacity:.75", "stroke-width": 0.13, "stroke-linejoin": "round", "stroke-linecap": "round",
});
layers.route.append(line);
const jamShapes = [0, 1, 2].map(() => shape("rect", { width: 3, height: 3, rx: 0.4, style: "fill:var(--jam);opacity:.38" }));
layers.jams.append(...jamShapes);
const man = shape("g", {});
man.append(
  shape("circle", { r: 0.46, style: "fill:#ffd54a;stroke:#20211f", "stroke-width": 0.06 }),
  shape("text", { y: 0.2, "font-size": 0.56, "text-anchor": "middle" }, "🚲"),
);
layers.man.append(man);

function drawStops(done) {
  layers.stops.replaceChildren();
  for (let i = 0; i < day.tiffins; i++) {
    const status = done.filter(([, tiffin]) => tiffin === i).length;
    for (const [cell, over, office] of [[day.homes[i], status > 0, false], [day.offices[i], status > 1, true]]) {
      const [x, y] = middle(cell);
      const style = `fill:var(${office ? "--office" : "--home"})`;
      const group = shape("g", { opacity: over ? 0.28 : 1 });
      group.append(
        office ? shape("circle", { cx: x, cy: y, r: 0.38, style }) : shape("rect", { x: x - 0.36, y: y - 0.36, width: 0.72, height: 0.72, rx: 0.1, style }),
        shape("text", { x, y: y + 0.19, "font-size": 0.52, "font-weight": 700, "text-anchor": "middle", style: `fill:${office ? "#fff" : "var(--on-home)"}` }, i + 1),
      );
      layers.stops.append(group);
    }
  }
}

// Shows the round as it is after `minute` minutes.
function draw(round, minute) {
  const next = round.trail.findIndex(([at]) => at > minute);
  const past = next < 0 ? round.trail : round.trail.slice(0, next);
  const [at, cell] = past.at(-1);
  let [x, y] = middle(cell);
  if (next > 0) {
    const [then, there] = round.trail[next];
    const [tx, ty] = middle(there);
    const share = (minute - at) / (then - at); // slow in a jam or after a slip
    [x, y] = [x + (tx - x) * share, y + (ty - y) * share];
  }
  man.setAttribute("transform", `translate(${x} ${y})`);
  line.setAttribute("points", [...past.map(([, c]) => middle(c)), [x, y]].map((p) => p.join(",")).join(" "));
  jamsAt(day, minute).forEach(([r, c], k) => {
    jamShapes[k].setAttribute("x", c - 1);
    jamShapes[k].setAttribute("y", r - 1);
  });
  const done = round.events.filter(([when]) => when <= minute);
  drawStops(done);
  $("clock").textContent = `Minute ${Math.floor(minute)}${minute > LUNCH ? " (after lunch)" : ""}`;
  const last = done.at(-1);
  $("doing").textContent = last ? `Tiffin ${last[1] + 1} ${last[2] === DELIVERED ? "delivered" : "picked up"}` : "";
}

// ------------------------------------------------------------------------------ the agents

async function decide(agent) {
  const simulator = new Simulator(day);
  let [thinking, plan] = [0, null];
  while (simulator.left.length) {
    const start = performance.now();
    let tiffin;
    if (agent === "nearest") tiffin = nearestStop(simulator);
    else if (agent === "ga") {
      plan ??= evolve(day, usual, seed).plan;
      tiffin = plan.shift();
    } else {
      const seen = new ort.Tensor("float32", simulator.observe(), [1, 89]);
      const { values } = await session.run({ seen });
      tiffin = favourite(simulator, values.data);
    }
    thinking += performance.now() - start;
    simulator.step(tiffin);
  }
  const times = simulator.deliveredAt.slice(0, day.tiffins);
  return {
    trail: simulator.trail, events: simulator.events, times, thinking,
    average: times.reduce((a, b) => a + b) / times.length,
    last: Math.max(...times),
    onTime: times.filter((time) => time <= LUNCH).length,
  };
}

function cells(tag, texts) {
  return texts.map((text) => Object.assign(document.createElement(tag), { textContent: text }));
}

function showScores() {
  const agent = chosen("agent");
  $("scores").replaceChildren(
    ...Object.entries(rounds).map(([key, round]) => {
      const row = document.createElement("tr");
      row.className = key === agent ? "chosen" : "";
      row.append(...cells("td", [NAMES[key], round.average.toFixed(1), round.last, `${Math.round((100 * round.onTime) / day.tiffins)}%`]));
      return row;
    }),
  );
  $("tiffins").replaceChildren(
    ...rounds[agent].times.map((time, i) => {
      const item = document.createElement("li");
      const late = time > LUNCH;
      item.append(`Tiffin ${i + 1}: ${time} min `, Object.assign(document.createElement("span"), { className: late ? "bad" : "good", textContent: late ? "late" : "✓" }));
      return item;
    }),
  );
}

// ------------------------------------------------------------------------------ playing

function animate() {
  cancelAnimationFrame(playing);
  const round = rounds[chosen("agent")];
  if (!round) return;
  if (calm.matches) return draw(round, round.last);
  const start = performance.now();
  const frame = (now) => {
    const minute = Math.min(round.last, (Math.max(0, now - start) / 1000) * MINUTES_PER_SECOND);
    draw(round, minute);
    if (minute < round.last) playing = requestAnimationFrame(frame);
  };
  playing = requestAnimationFrame(frame);
}

function show() {
  const agent = chosen("agent");
  showScores();
  const time = rounds[agent].thinking;
  $("status").textContent = `${NAMES[agent]} needed ${time < 10 ? time.toFixed(1) : Math.round(time)} ms to think, for the whole day, on this device.`;
  animate();
}

let work = Promise.resolve(); // one day after the other, also if somebody moves the slider quickly
function newDay(fresh) {
  if (!usual) return work; // still loading
  if (fresh) seed = Math.floor(Math.random() * 1e6);
  work = work.then(async () => {
    day = makeDay(seed, Number($("count").value), Number(chosen("rain")));
    rounds = {};
    for (const agent of ["nearest", "ga", ...(session ? ["dqn"] : [])]) rounds[agent] = await decide(agent);
    $("day").textContent = `Day ${seed}`;
    show();
  });
  return work;
}

const toMap = () => $("map").scrollIntoView({ block: "nearest", behavior: calm.matches ? "auto" : "smooth" });
$("new").addEventListener("click", () => newDay(true).then(toMap));
$("again").addEventListener("click", () => {
  toMap();
  animate();
});
$("count").addEventListener("input", () => ($("shown").textContent = $("count").value));
$("count").addEventListener("change", () => newDay(false));
for (const input of document.querySelectorAll("input[name=rain]")) input.addEventListener("change", () => newDay(false));
for (const input of document.querySelectorAll("input[name=agent]")) input.addEventListener("change", show);

usual = await (await fetch("usual_traffic.json")).json();
try {
  session = await ort.InferenceSession.create(MODEL, { executionProviders: ["wasm"] });
} catch (error) {
  console.error(error);
  const dqn = document.querySelector("input[value=dqn]");
  dqn.disabled = true;
  document.querySelector("input[value=nearest]").checked = true;
}
await newDay(true);
if (!session) $("status").textContent = "The network could not be loaded, so only the other two play. Check your connection.";
for (const button of [$("new"), $("again")]) button.disabled = false;
