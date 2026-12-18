// The page: choose a model, draw a kolam, slide between two of them. The maths is in kolam.js.
import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.wasm.bundle.min.mjs";
import { paint, randomPoint, SIDE, slerp, THEMES } from "./kolam.js";

// To roll back, set VERSION to the last good tag. `?local` takes the models from this folder.
const VERSION = "v0.1.0";
const LOCAL = new URLSearchParams(location.search).has("local");
const MODELS = {
  vae: { name: "VAE", repo: "kolam-kala-vae", latent: 32 },
  gan: { name: "GAN", repo: "kolam-kala-dcgan", latent: 100 },
};
const MORPH = matchMedia("(prefers-reduced-motion: reduce)").matches ? 0 : 900; // milliseconds
const PNG_SIZE = 1024;

ort.env.wasm.numThreads = 1; // more threads need special headers, and one is fast enough
ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";

const $ = (id) => document.getElementById(id);
const [status, generate, slider, save] = ["status", "generate", "slider", "save"].map($);
const choices = [...document.querySelectorAll("input[name=model]")];
let model = null; // the chosen entry of MODELS, once it is loaded
let theme = THEMES.flour;
let picture = null; // what is on the large canvas, 64 x 64 numbers
let turn = 0; // goes up when something new starts, so that an old animation stops

function show(canvas, numbers) {
  const size = canvas.width;
  canvas.getContext("2d").putImageData(new ImageData(paint(numbers, size, theme), size, size), 0, 0);
}

async function draw(z) {
  const result = await model.session.run({ z: new ort.Tensor("float32", z, [1, z.length]) });
  return result.picture.data.slice();
}

function showEnds() {
  show($("from"), model.ends[0].picture);
  show($("to"), model.ends[1].picture);
}

// A session can only do one thing at a time. While it draws, we remember only the newest wish.
let [busy, wish] = [false, null];
async function slideTo(t) {
  wish = t;
  if (busy) return;
  busy = true;
  try {
    while (wish !== null) {
      const now = wish;
      wish = null;
      const [from, to] = model.ends;
      picture = now === 0 ? from.picture : now === 1 ? to.picture : await draw(slerp(from.z, to.z, now));
      show($("kolam"), picture);
    }
  } finally {
    busy = false;
  }
}

const free = async () => {
  while (busy) await new Promise(requestAnimationFrame);
};

async function drawNew() {
  const mine = ++turn;
  generate.disabled = true;
  await free();
  const z = randomPoint(model.latent);
  const start = performance.now();
  const made = { z, picture: await draw(z) };
  const took = performance.now() - start;
  // The old kolam moves to the left end of the slider, the new one to the right end.
  model.ends = [model.ends?.[1] ?? made, made];
  showEnds();
  status.textContent = `Drawn by the ${model.name} in ${Math.max(1, Math.round(took))} ms on this device.`;
  generate.disabled = false;
  const began = performance.now();
  for (let t = 0; t < 1 && mine === turn && model.ends[0] !== made; ) {
    t = Math.min(1, (performance.now() - began) / Math.max(1, MORPH));
    slider.value = t * 100;
    await slideTo(t);
    await new Promise(requestAnimationFrame);
  }
  if (mine === turn) {
    slider.value = 100;
    await slideTo(1);
  }
}

async function download(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: ${response.status}`);
  const total = Number(response.headers.get("content-length"));
  const [reader, parts] = [response.body.getReader(), []];
  let size = 0;
  for (let part = await reader.read(); !part.done; part = await reader.read()) {
    parts.push(part.value);
    size += part.value.length;
    const share = total ? ` ${Math.min(100, Math.round((size / total) * 100))}%` : "";
    status.textContent = `Loading the model (${(size / 1e6).toFixed(1)} MB)…${share}`;
  }
  return new Uint8Array(await new Blob(parts).arrayBuffer());
}

async function choose(key) {
  turn++;
  const controls = [generate, slider, save, ...choices];
  for (const control of controls) control.disabled = true;
  try {
    const next = MODELS[key];
    if (!next.session) {
      const url = LOCAL
        ? `models/${next.repo}.onnx`
        : `https://huggingface.co/ai-journey-india/${next.repo}/resolve/${VERSION}/model.onnx`;
      next.session = await ort.InferenceSession.create(await download(url), { executionProviders: ["wasm"] });
    }
    await free();
    model = next;
    if (!model.ends) {
      const z = randomPoint(model.latent);
      model.ends = [null, { z, picture: await draw(z) }]; // something for the slider to start from
    }
    for (const control of controls) control.disabled = false;
    await drawNew();
  } catch (error) {
    console.error(error);
    for (const control of choices) control.disabled = false;
    if (model) for (const control of controls) control.disabled = false;
    status.textContent = "The model could not be loaded. Check your connection and choose a model to try again.";
  }
}

generate.addEventListener("click", drawNew);
slider.addEventListener("input", () => {
  turn++;
  slideTo(slider.value / 100);
});
for (const choice of choices) choice.addEventListener("change", () => choose(choice.value));

for (const [key, entry] of Object.entries(THEMES)) {
  const label = document.createElement("label");
  const input = Object.assign(document.createElement("input"), { type: "radio", name: "theme", value: key });
  input.checked = entry === theme;
  const swatch = document.createElement("span");
  swatch.textContent = entry.name;
  swatch.style.background = entry.floor;
  swatch.style.color = entry.lines[0];
  input.addEventListener("change", () => {
    theme = entry;
    if (picture) show($("kolam"), picture);
    if (model) showEnds();
  });
  label.append(input, swatch);
  $("themes").append(label);
}

save.addEventListener("click", () => {
  if (!picture) return;
  const canvas = Object.assign(document.createElement("canvas"), { width: PNG_SIZE, height: PNG_SIZE });
  show(canvas, picture);
  canvas.toBlob((blob) => {
    const link = Object.assign(document.createElement("a"), {
      href: URL.createObjectURL(blob),
      download: `kolam-${model.name.toLowerCase()}.png`,
    });
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 10_000);
  }, "image/png");
});

await choose(choices.find((choice) => choice.checked).value);
