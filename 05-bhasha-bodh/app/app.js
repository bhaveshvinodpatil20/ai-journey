// The page: type a sentence, show the three best intents. The text work is in bhasha.js.
import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.wasm.bundle.min.mjs";
import { best, clean, pieceNumbers, toIndex, wordNumbers } from "./bhasha.js";

// To roll back, set VERSION to the last good tag. `?local` takes the models from ../outputs, for
// which the server has to start one folder higher.
const VERSION = "v0.1.0";
const LOCAL = new URLSearchParams(location.search).has("local");
const MODELS = {
  gru: {
    name: "GRU",
    repo: "bhasha-bodh-gru",
    file: "model.onnx",
    words: "vocab.json",
    read: (text) => JSON.parse(text),
    numbers: wordNumbers,
  },
  muril: {
    name: "MuRIL",
    repo: "bhasha-bodh-muril",
    file: "model_int8.onnx",
    words: "vocab_small.txt",
    read: (text) => text.trimEnd().split("\n"),
    numbers: pieceNumbers,
  },
};

ort.env.wasm.numThreads = 1; // more threads need special headers
ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";

const $ = (id) => document.getElementById(id);
const [input, status, result, answers] = ["text", "status", "result", "answers"].map($);
const choices = [...document.querySelectorAll("input[name=model]")];
const examples = [...document.querySelectorAll("#examples button")];
let names = []; // [key, English, Hindi] for each of the 60 intents
let model = null; // the chosen entry of MODELS, once it is loaded

function element(tag, text = "", attributes = {}) {
  return Object.assign(document.createElement(tag), { textContent: text }, attributes);
}

function show(found, text) {
  answers.replaceChildren(
    ...found.map(({ label, share }) => {
      const [key, en, hi] = names[label];
      const row = element("li");
      const name = element("b", `${en} · `);
      name.append(element("span", hi, { lang: "hi" }));
      const [bar, fill] = [element("span", "", { className: "bar" }), element("i")];
      fill.style.width = `${share * 100}%`;
      bar.append(fill);
      row.append(name, element("span", `${Math.round(share * 100)}%`, { className: "share" }));
      row.append(element("code", key), bar);
      return row;
    }),
  );
  const words = clean(text).split(" ");
  const latin = words.filter((word) => /[a-z]/.test(word)).length;
  $("script").hidden = model !== MODELS.gru || latin * 2 < words.length;
  $("unsure").hidden = found[0].share >= 0.5;
  result.hidden = false;
}

function lock(locked) {
  for (const control of [$("go"), ...examples, ...choices]) control.disabled = locked;
}

const breathe = () => new Promise((done) => setTimeout(done, 30)); // lets the browser paint first

async function ask() {
  const text = input.value;
  if (!model) return;
  if (!clean(text)) {
    result.hidden = true;
    status.textContent = "Type a request first. पहले कुछ लिखें।";
    return;
  }
  lock(true);
  try {
    const start = performance.now();
    const numbers = BigInt64Array.from(model.numbers(text, model.index), BigInt);
    const ids = new ort.Tensor("int64", numbers, [1, numbers.length]);
    const { scores } = await model.session.run({ ids });
    const time = performance.now() - start;
    show(best(scores.data), text);
    status.textContent = `${model.name} answered in ${time < 10 ? time.toFixed(1) : Math.round(time)} ms on this device.`;
  } catch (error) {
    console.error(error);
    result.hidden = true;
    status.textContent = "Something went wrong with this sentence. Please try another one.";
  } finally {
    lock(false);
  }
}

$("form").addEventListener("submit", (event) => {
  event.preventDefault();
  ask();
});
for (const button of examples) {
  button.addEventListener("click", async () => {
    input.value = button.textContent;
    await ask();
    $("form").scrollIntoView({ block: "nearest" }); // the answer stands above the examples
  });
}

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
      const folder = LOCAL
        ? `../outputs/${wanted.repo}`
        : `https://huggingface.co/ai-journey-india/${wanted.repo}/resolve/${VERSION}`;
      const words = await fetch(`${folder}/${wanted.words}`);
      if (!words.ok) throw new Error(`${words.url}: ${words.status}`);
      wanted.index = toIndex(wanted.read(await words.text()));
      const bytes = await download(`${folder}/${wanted.file}`, wanted.name);
      status.textContent = `Starting ${wanted.name}…`;
      await breathe();
      wanted.session = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
    }
    model = wanted;
    status.textContent = "Ready. तैयार है।";
  } catch (error) {
    console.error(error);
    status.textContent = `${wanted.name} could not be loaded. Check your connection and try again.`;
    const kept = Object.keys(MODELS).find((k) => MODELS[k] === model);
    if (kept) document.querySelector(`input[value=${kept}]`).checked = true;
  } finally {
    lock(!model);
    for (const choice of choices) choice.disabled = false;
  }
  if (model === wanted && clean(input.value)) await ask();
}
for (const choice of choices) choice.addEventListener("change", () => choose(choice.value));

names = await (await fetch("labels.json")).json();
await choose(choices.find((choice) => choice.checked).value);
