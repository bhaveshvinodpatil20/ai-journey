// The page: a drawing box, photos and examples. The reading itself is in akshar.js.
import { loadModel, NoInkError, SURE, toGray } from "./akshar.js";

// To roll back, set VERSION to the last good tag.
const VERSION = "v0.1.0";
const WEIGHTS = `https://huggingface.co/ai-journey-india/akshar-cnn/resolve/${VERSION}/model.safetensors`;
const PEN = 18;
const MAX_SIDE = 1024; // a 12 megapixel photo holds no more detail than we need

const $ = (id) => document.getElementById(id);
const [pad, answer, status, read] = ["pad", "answer", "status", "read"].map($);
const pen = pad.getContext("2d", { willReadFrequently: true });
let model = null;
let photo = null; // ImageData of a photo or example, at full size; null while drawing

function clear() {
  photo = null;
  pen.fillStyle = "#fff";
  pen.fillRect(0, 0, pad.width, pad.height);
  answer.replaceChildren();
}

// ---------------------------------------------------------------- drawing

function position(event) {
  const area = pad.getBoundingClientRect();
  return [
    ((event.clientX - area.left) / area.width) * pad.width,
    ((event.clientY - area.top) / area.height) * pad.height,
  ];
}

let last = null;
function stroke(event) {
  const to = position(event);
  pen.strokeStyle = "#000";
  pen.lineWidth = PEN;
  pen.lineCap = pen.lineJoin = "round";
  pen.beginPath();
  pen.moveTo(...last);
  pen.lineTo(...to);
  pen.stroke();
  last = to;
}

pad.addEventListener("pointerdown", (event) => {
  if (!event.isPrimary || event.button !== 0) return;
  if (photo) clear(); // a new drawing replaces the photo
  pad.setPointerCapture(event.pointerId);
  last = position(event);
  stroke(event); // a tap leaves a dot
});
pad.addEventListener("pointermove", (event) => {
  if (!last || !event.isPrimary) return;
  for (const part of event.getCoalescedEvents?.() ?? []) stroke(part);
  stroke(event);
});
for (const end of ["pointerup", "pointercancel"]) pad.addEventListener(end, () => (last = null));

// ---------------------------------------------------------------- photos and examples

function showPicture(image) {
  const { naturalWidth: w, naturalHeight: h } = image;
  const scale = Math.min(1, MAX_SIDE / Math.max(w, h));
  const full = document.createElement("canvas");
  [full.width, full.height] = [Math.round(w * scale), Math.round(h * scale)];
  const context = full.getContext("2d");
  context.fillStyle = "#fff"; // transparent parts become paper
  context.fillRect(0, 0, full.width, full.height);
  context.imageSmoothingQuality = "high";
  context.drawImage(image, 0, 0, full.width, full.height);
  clear();
  photo = context.getImageData(0, 0, full.width, full.height);
  const fit = pad.width / Math.max(full.width, full.height);
  const [width, height] = [full.width * fit, full.height * fit];
  pen.drawImage(full, (pad.width - width) / 2, (pad.height - height) / 2, width, height);
  readIt();
}

$("photo").addEventListener("change", async (event) => {
  const [file] = event.target.files;
  event.target.value = ""; // so that the same photo can be chosen again
  if (!file) return;
  const image = new Image();
  image.src = URL.createObjectURL(file);
  try {
    await image.decode();
    showPicture(image);
  } catch {
    status.textContent = "This file can't be opened as a picture.";
  } finally {
    URL.revokeObjectURL(image.src);
  }
});

for (const button of document.querySelectorAll("#examples button")) {
  button.addEventListener("click", async () => {
    const image = button.firstElementChild;
    await image.decode();
    showPicture(image);
  });
}

// ---------------------------------------------------------------- reading

function element(tag, className, text = "") {
  const node = document.createElement(tag);
  node.className = className;
  node.textContent = text;
  return node;
}

/** Never "100%": the model can be sure and wrong. */
function percentText(confidence) {
  if (confidence > 0.99) return ">99%";
  if (confidence < 0.01) return "<1%";
  return `${Math.round(confidence * 100)}%`;
}

function showAnswer(top3) {
  const list = document.createElement("ol");
  for (const { label, romanisation, confidence } of top3) {
    const letter = element("span", "letter", label);
    letter.lang = "hi";
    const track = element("span", "track");
    const bar = document.createElement("i");
    bar.style.width = `${confidence * 100}%`;
    track.append(bar);
    const row = document.createElement("li");
    const percent = element("span", "percent", percentText(confidence));
    row.append(letter, element("span", "", romanisation), track, percent);
    list.append(row);
  }
  answer.replaceChildren(list);
  if (top3[0].confidence < SURE) {
    answer.append(element("p", "warn", "Not sure about this one: please check it by eye."));
  }
}

function readIt() {
  if (!model) return;
  const { data, width, height } = photo ?? pen.getImageData(0, 0, pad.width, pad.height);
  const start = performance.now();
  try {
    const top3 = model.predict(toGray(data), width, height);
    const time = Math.max(1, Math.round(performance.now() - start));
    showAnswer(top3);
    status.textContent = `Read in ${time} ms on this device, by model ${VERSION}.`;
  } catch (error) {
    if (!(error instanceof NoInkError)) throw error;
    answer.replaceChildren();
    status.textContent = "The picture looks empty. Draw or photograph one letter first.";
  }
}

async function start() {
  try {
    const response = await fetch(WEIGHTS);
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    model = loadModel(await response.arrayBuffer());
    for (let i = 0; i < 2; i++) model.probabilities(new Float32Array(32 * 32)); // warm up
    read.disabled = false;
    status.textContent = "Ready. Nothing you draw leaves this device.";
    if (photo) readIt();
  } catch (error) {
    console.error(error);
    status.textContent = "The model could not be loaded. Check the connection, then reload the page.";
  }
}

read.addEventListener("click", readIt);
$("clear").addEventListener("click", () => {
  clear();
  if (model) status.textContent = "Ready. Nothing you draw leaves this device.";
});
clear();
start();
