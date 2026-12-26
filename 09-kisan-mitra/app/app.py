"""The Space of Kisan Mitra: speak, send a photo or type, and hear the answer in Hindi.

Everything that needs a GPU happens in one @spaces.GPU call (ADR 0003). The page and the gateway in
`api/` use the same function. `python app/deploy.py` puts this on Hugging Face.
"""

import base64
import json
import os
import sys
from pathlib import Path

try:
    import spaces  # on ZeroGPU this has to come before torch
except ImportError:
    spaces = None

import gradio as gr

# On the Space, src/ and common/ sit next to this file. In the repo they are one and two levels up.
HERE = Path(__file__).resolve().parent
for path in (HERE, HERE.parent):
    sys.path.insert(0, str(path))

from common import get_logger  # noqa: E402
from src.contract import to_dict  # noqa: E402
from src.pipeline import KisanMitra  # noqa: E402

ON_SPACE = bool(os.getenv("SPACE_ID"))
GPU_SECONDS = 45  # the most that one answer may take
MAX_TEXT = 500
MAX_BASE64 = 11_000_000  # 8 MB of photo
INDEX = HERE / "index"

log = get_logger("kisan-mitra.app")
state: dict = {}


def mitra() -> KisanMitra:
    """Every model at once. On the Space this runs at the start, as ZeroGPU wants it."""
    if "mitra" not in state:
        if ON_SPACE:
            from safetensors.numpy import load_file

            lines = (INDEX / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
            vectors = load_file(INDEX / "vectors.safetensors")["vectors"]
            state["mitra"] = KisanMitra.on_space([json.loads(x) for x in lines if x], vectors)
        else:
            state["mitra"] = KisanMitra.load()
    return state["mitra"]


def on_gpu(f):
    return spaces.GPU(duration=GPU_SECONDS)(f) if spaces is not None else f


@on_gpu
def respond(kind: str, data: bytes | str, speak: bool) -> dict:
    """Speech to text, router, search, language model and voice: one call, one wait for a GPU."""
    return to_dict(mitra().respond(data, kind, speak))


def ask(kind: str, data: str, speak: bool = True) -> dict:
    """The API of this Space. `data`: the question, or a voice note or photo as base64."""
    if kind not in ("text", "voice", "photo"):
        raise gr.Error("kind has to be text, voice or photo")
    if not data or len(data) > (MAX_TEXT if kind == "text" else MAX_BASE64):
        raise gr.Error("data is empty or too long")
    try:
        content = data if kind == "text" else base64.b64decode(data, validate=True)
    except ValueError:
        raise gr.Error("data is not base64") from None
    answer = respond(kind, content, bool(speak))
    log.info("%s -> %s %s", kind, answer["intent"], answer["seconds"])  # never the words
    return answer


# ---------------------------------------------------------------------------------------------
# The page

NOTHING = "पहले बोलिए, लिखिए या पत्ते की फोटो दीजिए। · Speak, type or add a photo first."
FAILED = (
    "अभी जवाब नहीं दे पा रहा हूँ। शायद आज का मुफ़्त GPU समय खत्म हो गया है। Hugging Face पर लॉग इन करके "
    "या बाद में फिर कोशिश करें। · The free GPU time may be used up. Log in to Hugging Face, or "
    "come back later."
)


def show(kind: str, content: bytes | str | None):
    """From one input of the page to what it shows: words, voice, details."""
    if not content or not content.strip():
        return NOTHING, None, ""
    try:
        answer = respond(kind, content[:MAX_TEXT] if kind == "text" else content, True)
    except Exception as error:  # no quota left, or no GPU here
        log.warning("no answer: %s", type(error).__name__)
        return FAILED, None, ""
    heard = f"**मैंने सुना:** {answer['heard']}\n\n" if answer["heard"] else ""
    links = "".join(f"\n- {link}" for link in answer["links"])
    seconds = answer["seconds"]
    details = " · ".join(f"{name} {value:.1f} s" for name, value in seconds.items())
    details += f" · {sum(seconds.values()):.1f} s on the GPU"
    return heard + answer["text"] + (f"\n{links}" if links else ""), voice_of(answer), details


def voice_of(answer: dict):
    """Samples for the player of the page. Gradio deletes its copy within ten minutes."""
    if not answer["voice"]:
        return None
    from src.speech.audio import RATE, read_samples

    return RATE, read_samples(base64.b64decode(answer["voice"]))


def show_file(kind: str, path: str | None):
    return show(kind, Path(path).read_bytes() if path else None)


with gr.Blocks(title="Kisan Mitra", delete_cache=(300, 300)) as demo:
    gr.Markdown(
        "# Kisan Mitra · किसान मित्र\n"
        "किसान क्रेडिट कार्ड और दूसरी सरकारी योजनाओं के बारे में हिंदी में पूछिए, और जवाब हिंदी में सुनिए।  \n"
        "Ask about government schemes for farmers in Hindi, and hear the answer in Hindi.\n\n"
        "**जवाब गलत हो सकता है। आखिरी फैसला दफ़्तर का होता है।** · **It can be wrong; the office "
        "decides.** It never names a pesticide or a dose, and it names no disease from a photo.\n\n"
        "This page has all our sections on the Kisan Credit Card, but only one or two on PM-KISAN, "
        "crop insurance and the Soil Health Card: the rest needs permission to be published.  \n"
        "Your voice, photo or question is sent to this Space to be answered. We don't keep it."
    )
    with gr.Tab("बोलिए · Speak"):
        voice = gr.Audio(sources=["microphone", "upload"], type="filepath", format="wav",
                         label="30 सेकंड तक · up to 30 seconds")  # fmt: skip
        ask_voice = gr.Button("जवाब सुनिए · Answer", variant="primary")
    with gr.Tab("लिखिए · Type"):
        text = gr.Textbox(label="आपका सवाल · Your question", max_length=MAX_TEXT)
        ask_text = gr.Button("जवाब सुनिए · Answer", variant="primary")
        gr.Examples(["केसीसी के लिए कौन से कागज़ लगते हैं?", "मिट्टी का कार्ड कितने साल में बनता है?"], text)
    with gr.Tab("पत्ते की फोटो · Leaf photo"):
        photo = gr.Image(sources=["upload", "webcam"], type="filepath", label="एक पत्ता, पास से")
        ask_photo = gr.Button("जवाब सुनिए · Answer", variant="primary")
    words = gr.Markdown()
    sound = gr.Audio(label="जवाब · Answer", autoplay=True, interactive=False)
    details = gr.Markdown()
    out = [words, sound, details]
    hidden = {"api_visibility": "private"}
    ask_voice.click(lambda path: show_file("voice", path), voice, out, **hidden)
    ask_text.click(lambda question: show("text", question), text, out, **hidden)
    text.submit(lambda question: show("text", question), text, out, **hidden)
    ask_photo.click(lambda path: show_file("photo", path), photo, out, **hidden)
    gr.Markdown(
        "Built by [Raj](https://github.com/rajpatil1390) and [Bhavesh Patil]"
        "(https://github.com/bhaveshvinodpatil20) as part of [ai-journey]"
        "(https://github.com/bhaveshvinodpatil20/ai-journey/tree/main/09-kisan-mitra)."
    )
    gr.api(ask, api_name="ask")

if ON_SPACE:
    mitra()

if __name__ == "__main__":
    demo.launch()
