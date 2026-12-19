// The page: choose a photo, show the boxes, count them. The maths is in sadak.js.
import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.wasm.bundle.min.mjs";
import { count, DAMAGE, priority, toBoxes, toInput } from "./sadak.js";

// To roll back, set VERSION to the last good tag. `?local` takes the models from this folder.
const VERSION = "v0.1.0";
const LOCAL = new URLSearchParams(location.search).has("local");
// `start` is where the slider begins: the best balance on our validation photos.
const MODELS = {
  ssdlite: { name: "SSDLite", repo: "sadak-suraksha-ssdlite", side: 320, overlap: 0.5, start: 0.25 },
  rtdetr: { name: "RT-DETRv2", repo: "sadak-suraksha-rtdetr", side: 512, overlap: null, start: 0.45 },
};
const MAX_SIDE = 1280; // a 12 megapixel photo holds no more detail than the model can use

ort.env.wasm.numThreads = 1; // more threads need special headers
ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";

const $ = (id) => document.getElementById(id);
const [input, status, result, canvas, slider] = ["photo", "status", "result", "picture", "slider"].map($);
const choices = [...document.querySelectorAll("input[name=model]")];
const examples = [...document.querySelectorAll("#examples button")];
let model = null; // the chosen entry of MODELS, once it is loaded
let photo = null; // a canvas with the photo
let found = []; // every box in it, also the unsure ones

function element(tag, text = "", attributes = {}) {
  return Object.assign(document.createElement(tag), { textContent: text }, attributes);
}

function draw(shown) {
  [canvas.width, canvas.height] = [photo.width, photo.height];
  const pen = canvas.getContext("2d");
  pen.drawImage(photo, 0, 0);
  const unit = canvas.width / (canvas.clientWidth || canvas.width); // one pixel on the screen
  pen.font = `600 ${12 * unit}px system-ui, "Noto Sans Devanagari", "Nirmala UI", sans-serif`;
  pen.textBaseline = "middle";
  // The surest box comes last, so that it lies on top.
  for (const { label, score, box } of [...shown].reverse()) {
    const { en, hi, color } = DAMAGE[label];
    const [left, top, right, bottom] = box.map((x, i) => x * (i % 2 ? canvas.height : canvas.width));
    for (const [line, width] of [["#000000", 4.5], [color, 2.5]]) {
      [pen.strokeStyle, pen.lineWidth] = [line, width * unit];
      pen.strokeRect(left, top, right - left, bottom - top);
    }
    const text = `${en} / ${hi} ${Math.round(score * 100)}%`;
    const [wide, high] = [pen.measureText(text).width + 8 * unit, 18 * unit];
    const x = Math.max(0, Math.min(left, canvas.width - wide));
    const y = top >= high ? top - high : Math.min(top, canvas.height - high);
    pen.fillStyle = color;
    pen.fillRect(x, y, wide, high);
    pen.fillStyle = "#000000";
    pen.fillText(text, x + 4 * unit, y + high / 2);
  }
}

function show() {
  if (!photo) return;
  const limit = Number(slider.value) / 100;
  $("limit").textContent = `${slider.value}%`;
  const shown = found.filter((one) => one.score >= limit);
  result.hidden = false;
  draw(shown);
  const counts = count(shown);
  const level = priority(counts);
  $("priority").className = level.key;
  $("level").textContent = level.en;
  $("level-hi").textContent = level.hi;
  $("hint").hidden = level.key !== "none";
  $("counts").replaceChildren(
    ...DAMAGE.map(({ en, hi, color }, label) => {
      const row = element("li");
      const names = element("span", `${en} / `);
      names.append(element("span", hi, { lang: "hi" }));
      const mark = element("i");
      mark.style.background = color;
      row.append(mark, names, element("b", String(counts[label])));
      return row;
    }),
  );
}

function lock(locked) {
  for (const control of [input, slider, ...choices, ...examples]) control.disabled = locked;
}

const breathe = () => new Promise((done) => setTimeout(done, 30)); // lets the browser paint first

async function look() {
  if (!model || !photo) return;
  lock(true);
  status.textContent = "Looking at the road…";
  await breathe();
  try {
    const start = performance.now();
    const { data, width, height } = photo.getContext("2d").getImageData(0, 0, photo.width, photo.height);
    const x = new ort.Tensor("float32", toInput(data, width, height, model.side), [1, 3, model.side, model.side]);
    const answer = await model.session.run({ photo: x });
    found = toBoxes(answer.boxes.data, answer.scores.data, { overlap: model.overlap });
    show();
    const time = ((performance.now() - start) / 1000).toFixed(1);
    status.textContent = `${model.name} answered in ${time} s on this device.`;
  } catch (error) {
    console.error(error);
    result.hidden = true;
    status.textContent = "Something went wrong with this photo. Please try another one.";
  } finally {
    lock(false);
  }
}

function open(image) {
  const { naturalWidth: w, naturalHeight: h } = image;
  const scale = Math.min(1, MAX_SIDE / Math.max(w, h));
  photo = element("canvas", "", { width: Math.round(w * scale), height: Math.round(h * scale) });
  const pen = photo.getContext("2d", { willReadFrequently: true });
  pen.imageSmoothingQuality = "high";
  pen.drawImage(image, 0, 0, photo.width, photo.height);
  return look();
}

input.addEventListener("change", async () => {
  const [file] = input.files;
  input.value = ""; // so that the same photo can be chosen again
  if (!file) return;
  result.hidden = true; // an old answer must never stand next to a new photo
  const image = new Image();
  image.src = URL.createObjectURL(file);
  try {
    await image.decode();
  } catch (error) {
    console.error(error);
    photo = null;
    status.textContent = "This file could not be read as a photo. Please try another one.";
    return;
  } finally {
    URL.revokeObjectURL(image.src);
  }
  await open(image);
});
for (const button of examples) button.addEventListener("click", () => open(button.querySelector("img")));
slider.addEventListener("input", show);
addEventListener("resize", show);

async function download(url, name) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: ${response.status}`);
  const total = Number(response.headers.get("content-length"));
  const [reader, parts] = [response.body.getReader(), []];
  let size = 0;
  for (let part = await reader.read(); !part.done; part = await reader.read()) {
    parts.push(part.value);
    size += part.value.length;
    const share = total ? `, ${Math.min(100, Math.round((size / total) * 100))}%` : "";
    status.textContent = `Loading ${name} (${(size / 1e6).toFixed(1)} MB${share})…`;
  }
  return new Uint8Array(await new Blob(parts).arrayBuffer());
}

async function choose(key) {
  const wanted = MODELS[key];
  lock(true);
  try {
    if (!wanted.session) {
      const url = LOCAL
        ? `${wanted.repo}.onnx`
        : `https://huggingface.co/ai-journey-india/${wanted.repo}/resolve/${VERSION}/model.onnx`;
      const bytes = await download(url, wanted.name);
      status.textContent = `Starting ${wanted.name}…`;
      await breathe();
      wanted.session = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
    }
    model = wanted;
    slider.value = Math.round(wanted.start * 100);
    status.textContent = "Ready. तैयार है।";
  } catch (error) {
    console.error(error);
    status.textContent = `${wanted.name} could not be loaded. Check your connection and try again.`;
    if (model) document.querySelector(`input[value=${Object.keys(MODELS).find((k) => MODELS[k] === model)}]`).checked = true;
  } finally {
    lock(!model);
    for (const choice of choices) choice.disabled = false;
  }
  if (model === wanted) await look();
}
for (const choice of choices) choice.addEventListener("change", () => choose(choice.value));

await choose(choices.find((choice) => choice.checked).value);
