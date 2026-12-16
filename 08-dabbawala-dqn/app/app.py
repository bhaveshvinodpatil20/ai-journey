"""Gradio demo for Dabbawala DQN, built to run as a Hugging Face Space."""

import sys
from pathlib import Path

import gradio as gr

# A Space starts this file directly, so make `src` and `common` importable.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import get_logger, record_feedback, timed  # noqa: E402
from src.predictor import ModelNotReadyError, Predictor  # noqa: E402
from src.settings import Settings  # noqa: E402

settings = Settings.from_env()
log = get_logger("dabbawala-dqn.app", settings.log_level)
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
    record_feedback("dabbawala-dqn", helpful, comment)
    return "Thank you!", ""


with gr.Blocks(title="Dabbawala DQN") as demo:
    gr.Markdown("# Dabbawala DQN")
    gr.Markdown("Learns a good lunchbox delivery round, inspired by Mumbai's dabbawalas.")
    value = gr.Textbox(label="Stops as JSON, for example [[2, 3], [5, 1]]")
    button = gr.Button("Run", variant="primary")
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
