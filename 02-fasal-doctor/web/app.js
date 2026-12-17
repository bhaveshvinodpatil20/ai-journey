// The page: choose a photo, show the top 3 and the heatmap. The image steps are in fasal.js.
import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.wasm.bundle.min.mjs";
import { enlarge, LABELS, overlay, SIDE, SURE, toInput, toSquare } from "./fasal.js";

// To roll back, set VERSION to the last good tag. `?model=model.onnx` tries a local file.
const VERSION = "v0.1.0";
const MODEL =
  new URLSearchParams(location.search).get("model") ??
  `https://huggingface.co/ai-journey-india/fasal-doctor-efficientnet-b0/resolve/${VERSION}/model.onnx`;
const MAX_SIDE = 1600; // a 12 megapixel photo holds no more detail than we need

ort.env.wasm.numThreads = 1; // more threads need special headers, and one is fast enough
ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";

const $ = (id) => document.getElementById(id);
const [input, status, answer, pictures] = ["photo", "status", "answer", "pictures"].map($);
const examples = [...document.querySelectorAll("#examples button")];
let session = null;

function element(tag, text, attributes = {}) {
  const made = Object.assign(document.createElement(tag), attributes);
  if (text) made.textContent = text;
  return made;
}

function show(probs, square, heat) {
  const top = [...probs.keys()].sort((a, b) => probs[b] - probs[a]).slice(0, 3);
  answer.replaceChildren();
  if (probs[top[0]] < SURE) {
    const warning = element("p", "⚠️ Not sure about this one. Take a new photo: one leaf, close up, in daylight, on a plain background. ", { className: "warn" });
    warning.append(element("span", "मॉडल को पक्का यकीन नहीं है। एक पत्ती की, पास से, दिन की रोशनी में दोबारा फ़ोटो लें।", { lang: "hi" }));
    answer.append(warning);
  }
  const list = element("ol");
  for (const i of top) {
    const [row, names, both] = [element("li"), element("div", "", { className: "names" }), element("span")];
    both.append(element("span", LABELS[i].en), element("span", LABELS[i].hi, { lang: "hi" }));
    names.append(both, element("span", `${(probs[i] * 100).toFixed(0)}%`, { className: "percent" }));
    const track = element("div", "", { className: "track" });
    const bar = element("i");
    bar.style.width = `${probs[i] * 100}%`;
    track.append(bar);
    row.append(names, track);
    list.append(row);
  }
  answer.append(list);

  const plain = overlay(square, new Float32Array(SIDE * SIDE));
  $("square").getContext("2d").putImageData(new ImageData(plain, SIDE, SIDE), 0, 0);
  $("heat").getContext("2d").putImageData(new ImageData(overlay(square, heat), SIDE, SIDE), 0, 0);
  pictures.hidden = false;
}

function pixelsOf(image) {
  const { naturalWidth: w, naturalHeight: h } = image;
  const scale = Math.min(1, MAX_SIDE / Math.max(w, h));
  const canvas = element("canvas", "", { width: Math.round(w * scale), height: Math.round(h * scale) });
  const context = canvas.getContext("2d", { willReadFrequently: true });
  context.imageSmoothingQuality = "high";
  context.drawImage(image, 0, 0, canvas.width, canvas.height);
  return context.getImageData(0, 0, canvas.width, canvas.height);
}

function clear() {
  answer.replaceChildren(); // an old answer must never stand next to a new photo
  pictures.hidden = true;
}

async function check(image) {
  if (!session) return;
  clear();
  status.textContent = "Looking at the leaf…";
  await new Promise((done) => setTimeout(done, 30)); // let the browser paint that line first
  const start = performance.now();
  const { data, width, height } = pixelsOf(image);
  const square = toSquare(data, width, height);
  const result = await session.run({ photo: new ort.Tensor("float32", toInput(square), [1, 3, SIDE, SIDE]) });
  const probs = result.probs.data;
  const best = probs.indexOf(Math.max(...probs));
  const cells = result.heat.data.length / LABELS.length;
  show(probs, square, enlarge(result.heat.data.slice(best * cells, (best + 1) * cells)));
  status.textContent = `Answered in ${Math.round(performance.now() - start)} ms on this device.`;
}

input.addEventListener("change", async () => {
  const [file] = input.files;
  input.value = ""; // so that the same photo can be chosen again
  if (!file) return;
  clear();
  const image = new Image();
  image.src = URL.createObjectURL(file);
  try {
    await image.decode();
    await check(image);
  } catch (error) {
    console.error(error);
    status.textContent = "This file could not be read as a photo. Please try another one.";
  } finally {
    URL.revokeObjectURL(image.src);
  }
});
for (const button of examples) button.addEventListener("click", () => check(button.querySelector("img")));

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

try {
  session = await ort.InferenceSession.create(await download(MODEL), { executionProviders: ["wasm"] });
  for (const control of [input, ...examples]) control.disabled = false;
  status.textContent = "Ready. तैयार है।";
} catch (error) {
  console.error(error);
  status.textContent = "The model could not be loaded. Check your connection and open the page again.";
}
