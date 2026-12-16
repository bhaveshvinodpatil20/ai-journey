"""Gradio demo for Akshar, built to run as a Hugging Face Space."""

import io
import sys
from pathlib import Path

import gradio as gr

# A Space starts this file directly, so make `src` and `common` importable.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import get_logger, record_feedback, timed  # noqa: E402
from src.labels import CHARS, ROMAN  # noqa: E402
from src.predictor import ModelNotReadyError, Predictor  # noqa: E402
from src.preprocess import NoInkError  # noqa: E402
from src.settings import Settings  # noqa: E402

SURE = 0.95  # chosen on the validation split, see notebooks/03_evaluation.ipynb
EXAMPLES = sorted(str(p) for p in (Path(__file__).parent / "examples").glob("*.png"))
# The sketchpad has no tool selected when it opens or after it is cleared, so the first stroke does
# nothing. Select the brush, and stop once it has stayed selected for 2 seconds.
PICK_BRUSH = """() => {
  let steady = 0;
  const timer = setInterval(() => {
    const tool = (name) => document.querySelector(`#sketch button[aria-label="${name}"]`);
    if (!tool("Brush")) { steady = 0; return; }
    const chosen = ["Brush", "Erase"].some((name) => tool(name)?.classList.contains("highlight"));
    if (chosen) { steady += 1; } else { steady = 0; tool("Brush").click(); }
    if (steady >= 20) clearInterval(timer);
  }, 100);
  setTimeout(() => clearInterval(timer), 20000);
}"""
# Setting the sketchpad to None rebuilds it, which takes seconds. Its own clear button is quick.
CLEAR_CANVAS = f"""() => {{
  document.querySelector('#sketch button[aria-label="Clear canvas"]')?.click();
  ({PICK_BRUSH})();
}}"""
CHOICES = [(f"{char}  ({roman})", char) for char, roman in zip(CHARS, ROMAN, strict=True)]

settings = Settings.from_env()
log = get_logger("akshar.app", settings.log_level)
predictor = Predictor(settings)


def read(image):
    """Return the top 3, a status line and the first guess (kept for the feedback buttons)."""
    if image is None:
        return None, "Draw or photograph one letter first.", None
    data = io.BytesIO()
    image.save(data, "PNG")
    try:
        if not predictor.ready:
            predictor.load()
        with timed("predict", log) as t:
            result = predictor.predict(data.getvalue())
    except ModelNotReadyError as exc:
        log.warning("no model: %s", exc)
        return None, "The model is not available right now. Please come back soon.", None
    except NoInkError:
        return None, "The picture looks empty. Draw or photograph one letter first.", None

    top3 = {f"{g['label']}  ({g['romanisation']})": g["confidence"] for g in result["top3"]}
    status = f"Read in {t.ms:.0f} ms by model {settings.model_version}."
    if result["confidence"] < SURE:
        status = f"**Not sure about this one: please check it by eye.** {status}"
    return top3, status, result


def read_drawing(sketch):
    return read(sketch and sketch["composite"])


def send_feedback(result, helpful: bool, correct: str | None):
    """Store right or wrong with the guess, but not the drawing."""
    if result is None:
        return "Read a letter first.", correct
    comment = f"read as {result['label']} at {result['confidence']:.2f}"
    if not helpful and correct:
        comment += f", should be {correct}"
    record_feedback("akshar", helpful, comment)
    return "Thank you! धन्यवाद!", None


# Gradio keeps every picture in a temporary folder. Every 5 minutes, delete those older than 5.
with gr.Blocks(title="Akshar", delete_cache=(300, 300)) as demo:
    gr.Markdown(
        "# अ Akshar\n"
        "Write **one** Devanagari consonant (क to ज्ञ) or digit (० to ९) and see the three most "
        "likely readings. It does not know vowels, matras or whole words."
    )
    last = gr.State()
    with gr.Row():
        with gr.Column():
            with gr.Tab("Draw"):
                sketch = gr.Sketchpad(
                    type="pil",
                    image_mode="RGB",
                    canvas_size=(320, 320),
                    brush=gr.Brush(default_size=18, colors=["#000000"], color_mode="fixed"),
                    layers=False,
                    transforms=(),
                    elem_id="sketch",
                    show_label=False,
                )
                with gr.Row():
                    clear = gr.Button("Clear")
                    read_sketch = gr.Button("Read it", variant="primary")
            with gr.Tab("Photo"):
                photo = gr.Image(type="pil", sources=["upload", "webcam"], show_label=False)
                gr.Markdown(
                    "One letter only, close up, dark ink on plain paper. No faces, no names."
                )
                read_photo = gr.Button("Read it", variant="primary")
                gr.Examples(EXAMPLES, photo, label="Or try one of these")
        with gr.Column():
            top3 = gr.Label(label="Most likely", num_top_classes=3)
            status = gr.Markdown()
            gr.Markdown("**Was this right?**")
            correct = gr.Dropdown(CHOICES, value=None, label="If not, which letter is it?")
            with gr.Row():
                yes = gr.Button("Yes")
                no = gr.Button("No")
            thanks = gr.Markdown()
            gr.Markdown(
                "We keep only the guess and your answer. Your drawing or photo is deleted within "
                "about 10 minutes. "
                "Use it to help with checking, not to give marks."
            )

    demo.load(None, None, None, js=PICK_BRUSH)
    answer = [top3, status, last]
    read_sketch.click(read_drawing, sketch, answer)
    read_photo.click(read, photo, answer)
    clear.click(lambda: (None, "", None, ""), None, [*answer, thanks], js=CLEAR_CANVAS)
    yes.click(lambda r, c: send_feedback(r, True, c), [last, correct], [thanks, correct])
    no.click(lambda r, c: send_feedback(r, False, c), [last, correct], [thanks, correct])

if __name__ == "__main__":
    try:
        predictor.load()  # now, so that the first visitor does not wait for it
    except Exception as exc:  # the page still opens, and `read` tries again
        log.warning("starting without a model: %s", exc)
    demo.launch(run_history=False)  # pictures should not stay in a shared browser
