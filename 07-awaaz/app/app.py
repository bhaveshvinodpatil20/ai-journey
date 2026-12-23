"""Awaaz: speak Hindi and read it in Devanagari, with an English translation if you like.

Runs as a Gradio Space on ZeroGPU. This folder is all that the Space gets, so nothing here is
imported from the rest of the repo.
"""

import logging
import math
import os
import time

try:
    import spaces  # on ZeroGPU this has to come before torch
except ImportError:  # only needed on Hugging Face
    spaces = None

import gradio as gr
import numpy as np

ON_SPACE = bool(os.getenv("SPACE_ID"))
RATE = 16_000
MAX_SECONDS = 30  # Whisper hears 30 seconds at a time
MIN_SECONDS = 0.5
GPU_SECONDS = 20  # the most that one recording may take on the GPU
MAX_NEW_TOKENS = 444  # 448 are possible, and four of them are Whisper's task tokens

FINE_TUNED, BASELINE = "Fine-tuned (Whisper small + LoRA)", "Baseline (Whisper base)"
MODELS = {
    # MODEL_DIR: a folder that 02_whisper_lora.ipynb saved, to try a model before it is published
    FINE_TUNED: (os.getenv("MODEL_DIR") or "ai-journey-india/awaaz-whisper-small-hi", "v0.1.0"),
    BASELINE: ("openai/whisper-base", "e37978b90ca9030d5170a5c07aadb050351a65bb"),
}

log = logging.getLogger("awaaz.app")
logging.basicConfig(level=logging.INFO)
loaded: dict = {}


def load(name: str):
    if name not in loaded:
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        repo, revision = MODELS[name]
        options = {} if os.path.isdir(repo) else {"revision": revision}
        device = "cuda" if ON_SPACE or torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32
        model = WhisperForConditionalGeneration.from_pretrained(repo, dtype=dtype, **options)
        model.generation_config.max_length = None  # we set max_new_tokens ourselves
        loaded[name] = (WhisperProcessor.from_pretrained(repo, **options), model.to(device).eval())
    return loaded[name]


if ON_SPACE:  # at the start and all on the GPU, not on the first recording: ZeroGPU asks for this
    for model_name in MODELS:
        load(model_name)


def on_gpu(duration: int):
    """@spaces.GPU on ZeroGPU; nothing at all anywhere else."""
    return spaces.GPU(duration=duration) if spaces is not None else (lambda f: f)


def is_stuck(text: str) -> bool:
    """Whisper sometimes ends in a loop: "the news of the news of the news of ..."."""
    words = text.lower().split()
    return len(words) > 20 and len(set(words)) < len(words) / 3


@on_gpu(duration=GPU_SECONDS)
def listen(audio: np.ndarray, name: str, translate: bool) -> tuple[list[str], float]:
    """Everything that uses the GPU, in one call: the Hindi text and, if asked, the English one."""
    import torch

    start = time.perf_counter()
    processor, model = load(name)
    inputs = processor(audio, sampling_rate=RATE, return_tensors="pt", return_attention_mask=True)
    inputs = inputs.to(model.device)
    options = {"language": "hi", "num_beams": 1, "do_sample": False}
    options["max_new_tokens"] = MAX_NEW_TOKENS
    texts = []
    for task in ("transcribe", "translate")[: 1 + translate]:
        for block in ({}, {"no_repeat_ngram_size": 6}):  # the second one only after a loop
            with torch.inference_mode():
                tokens = model.generate(
                    inputs.input_features.to(model.dtype),
                    attention_mask=inputs.attention_mask,
                    task=task,
                    **options,
                    **block,
                )
            text = processor.batch_decode(tokens, skip_special_tokens=True)[0].strip()
            if not is_stuck(text):
                break
        texts.append(text)
    return texts, time.perf_counter() - start


def read(path: str) -> tuple[int, np.ndarray]:
    """Any audio file -> (samples a second, samples)."""
    import soundfile

    try:  # WAV, which the microphone gives, and FLAC, MP3 and OGG
        samples, rate = soundfile.read(path, dtype="float32")
        return rate, samples
    except soundfile.LibsndfileError:  # M4A and others need ffmpeg, which the Space has
        return gr.processing_utils.audio_from_file(path)


def prepare(recording: tuple[int, np.ndarray]) -> np.ndarray:
    """Any rate, whole numbers or not, maybe stereo -> 16 kHz, one channel."""
    from scipy.signal import resample_poly

    rate, audio = recording
    if np.issubdtype(audio.dtype, np.integer):
        audio = audio / np.iinfo(audio.dtype).max
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if rate != RATE and len(audio):
        divisor = math.gcd(rate, RATE)
        audio = resample_poly(audio, RATE // divisor, rate // divisor)
    return audio.astype(np.float32)


NO_GPU = (
    "The GPU isn't available right now. Your free daily GPU time may be used up; logging in to "
    "Hugging Face gives more. · अभी GPU उपलब्ध नहीं है। थोड़ी देर बाद फिर कोशिश करें।"
)


def run(path, name: str, translate: bool):
    """Return the Hindi text, the English text and one line about the run."""
    if not path:
        return "", "", "Record or upload some speech first. · पहले कुछ बोलें या फ़ाइल चुनें।"
    try:
        recording = read(path)
    except Exception as error:
        log.warning("reading failed: %s", type(error).__name__)
        return "", "", "I can't read this file. Try WAV or MP3. · यह फ़ाइल पढ़ी नहीं जा सकी।"
    rate, samples = recording
    seconds = len(samples) / rate
    if seconds < MIN_SECONDS:
        return "", "", "That was too short. · रिकॉर्डिंग बहुत छोटी है।"
    if seconds > MAX_SECONDS:
        return (
            "",
            "",
            (f"Please keep it under {MAX_SECONDS} seconds. · कृपया {MAX_SECONDS} सेकंड से कम बोलें।"),
        )
    audio = prepare(recording)
    if np.abs(audio).max() < 0.005:  # Whisper invents words when it hears nothing
        return "", "", "I can't hear anything. Is the microphone on? · कुछ सुनाई नहीं दिया।"
    log.info("%.1f s of speech, %s, translate=%s", seconds, name, translate)  # never the words
    try:
        texts, took = listen(audio, name, bool(translate))
    except Exception as error:  # the visitor's daily GPU time is used up, or the queue is full
        log.warning("listening failed: %s", type(error).__name__)
        return "", "", NO_GPU
    status = f"{seconds:.1f} s of speech, {took:.1f} s of work. Check the text before you use it."
    return texts[0], texts[1] if len(texts) > 1 else "", status


with gr.Blocks(title="Awaaz", delete_cache=(60, 300)) as demo:
    gr.Markdown(
        "# Awaaz · आवाज़\n"
        "Speak Hindi, or upload a recording, and read it in Devanagari.  \n"
        "हिंदी में बोलें या रिकॉर्डिंग चुनें, और उसे देवनागरी में पढ़ें।\n\n"
        "**Audio isn't stored.** Your recording is sent to this Space and turned into text; its "
        "temporary copy is deleted within a few minutes. · "
        "**आपकी आवाज़ सहेजी नहीं जाती।**"
    )
    with gr.Row():
        with gr.Column():
            recording = gr.Audio(
                sources=["microphone", "upload"],
                type="filepath",
                buttons=[],  # no Share: it would publish the voice
                label=f"Your voice · आपकी आवाज़ (up to {MAX_SECONDS} s)",
            )
            model_choice = gr.Radio(list(MODELS), value=FINE_TUNED, label="Model")
            translate = gr.Checkbox(label="Rough English translation too · मोटा अंग्रेज़ी अनुवाद भी")
            button = gr.Button("Write it down · लिखो", variant="primary")
        with gr.Column():
            hindi = gr.Textbox(label="Hindi · हिंदी", lines=4, buttons=["copy"])
            english = gr.Textbox(label="English", lines=4, buttons=["copy"])
            status = gr.Markdown()
    button.click(run, [recording, model_choice, translate], [hindi, english, status])
    gr.Markdown(
        "It makes mistakes, above all with names, numbers and noise.  \n"
        "Built by Raj Patil and Bhavesh Patil as part of [ai-journey]"
        "(https://github.com/bhaveshvinodpatil20/ai-journey/tree/main/07-awaaz). Model card: "
        "[awaaz-whisper-small-hi](https://huggingface.co/ai-journey-india/awaaz-whisper-small-hi)."
    )

if __name__ == "__main__":
    demo.launch(run_history=False)  # or Gradio keeps every run in the visitor's browser
