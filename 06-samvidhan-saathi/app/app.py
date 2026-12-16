"""Gradio demo for Samvidhan Saathi, built to run as a Hugging Face Space."""

import sys
from pathlib import Path

import gradio as gr

# A Space starts this file directly, so make `src` and `common` importable.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import get_logger, record_feedback, timed  # noqa: E402
from src.predictor import ModelNotReadyError, Predictor  # noqa: E402
from src.settings import Settings  # noqa: E402

settings = Settings.from_env()
log = get_logger("samvidhan-saathi.app", settings.log_level)
predictor = Predictor(settings)


def run(value: str | None):
    """Return the prediction and a short status line."""
    if not value:
        return None, "Type something first."
    try:
        if not predictor.ready:
            predictor.load()
        with timed("predict", log) as t:
            result = predictor.predict(value)
    except ModelNotReadyError as exc:
        log.warning("no model: %s", exc)
        return None, "The model is not published yet. Please come back soon."
    return result, f"Model {settings.model_version} answered in {t.ms:.0f} ms"


def send_feedback(helpful: bool, comment: str):
    record_feedback("samvidhan-saathi", helpful, comment)
    return "Thank you!", ""


with gr.Blocks(title="Samvidhan Saathi") as demo:
    gr.Markdown("# Samvidhan Saathi")
    gr.Markdown("Answers questions about the Constitution of India and cites the Article.")
    value = gr.Textbox(label="A question about the Constitution")
    button = gr.Button("Ask", variant="primary")
    status = gr.Markdown()
    result = gr.JSON(label="Result")
    button.click(run, value, [result, status])

    comment = gr.Textbox(label="Was this right? Tell us more (optional, no personal details)")
    with gr.Row():
        yes = gr.Button("Yes")
        no = gr.Button("No")
    thanks = gr.Markdown()
    yes.click(lambda c: send_feedback(True, c), comment, [thanks, comment])
    no.click(lambda c: send_feedback(False, c), comment, [thanks, comment])

if __name__ == "__main__":
    demo.launch()
