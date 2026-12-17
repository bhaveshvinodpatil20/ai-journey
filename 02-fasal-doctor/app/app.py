"""Gradio demo for Fasal Doctor: a leaf photo in, the three most likely answers out."""

import io
import sys
from pathlib import Path

import gradio as gr

# The app starts this file directly, so make `src` and `common` importable.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import get_logger, record_feedback, timed  # noqa: E402
from src.labels import LABELS  # noqa: E402
from src.predictor import ModelNotReadyError, Predictor  # noqa: E402
from src.settings import Settings  # noqa: E402

SURE = 0.95  # chosen on the validation split, see notebooks/03_evaluation.ipynb
EXAMPLES = sorted(str(p) for p in (Path(__file__).parent / "examples").glob("*.jpg"))
CROPS = ", ".join(dict.fromkeys(f"{label.crop_hi} ({label.crop.lower()})" for label in LABELS))
NOTE = (
    "**Not expert advice: confirm with your local Krishi Vigyan Kendra** before you spray or pull "
    "out anything.  \n**यह विशेषज्ञ की सलाह नहीं है।** दवा छिड़कने या पौधे हटाने से पहले अपने नज़दीकी "
    "कृषि विज्ञान केंद्र से पुष्टि करें।"
)
LIMITS = (
    "**In our test with photos from real fields, only about 3 in 10 answers were right**, even "
    "though 99 in 100 were right on lab photos. It often calls a healthy plant sick.  \n"
    "**असली खेत की फ़ोटो पर 10 में से केवल लगभग 3 जवाब सही थे।** यह अक्सर स्वस्थ पौधे को भी बीमार बताता है।\n\n"
    f"It knows only four crops: {CROPS}. Shown any other plant, or no leaf at all, it "
    "still names one of these, and it may look sure."
)

settings = Settings.from_env()
log = get_logger("fasal-doctor.app", settings.log_level)
predictor = Predictor(settings)


def check(photo):
    """Return the top 3, the heatmap, a status line and the first guess (for the feedback)."""
    if photo is None:
        return None, None, "Add a photo of one leaf first. पहले एक पत्ती की फ़ोटो डालें।", None
    data = io.BytesIO()
    photo.convert("RGB").save(data, "PNG")
    try:
        if not predictor.ready:
            predictor.load()
        with timed("predict", log) as t:
            result = predictor.predict(data.getvalue())
    except ModelNotReadyError as exc:
        log.warning("no model: %s", exc)
        return None, None, "The model is not available right now. Please come back soon.", None

    top3 = {f"{g['en']} / {g['hi']}": g["confidence"] for g in result["top3"]}
    status = f"Answered in {t.ms:.0f} ms by model {settings.model_version}."
    if result["confidence"] < SURE:
        status = (
            "⚠️ **Not sure about this one.** Take a new photo: one leaf, close up, in daylight, on "
            "a plain background.  \n**मॉडल को पक्का यकीन नहीं है।** एक पत्ती की, पास से, दिन की रोशनी में "
            f"दोबारा फ़ोटो लें।  \n{status}"
        )
    guess = {"key": result["key"], "confidence": result["confidence"]}
    return top3, result["heatmap"], status, guess


def send_feedback(guess, helpful: bool):
    """Store right or wrong with the guess, but not the photo."""
    if guess is None:
        return "Check a photo first."
    record_feedback("fasal-doctor", helpful, f"{guess['key']} at {guess['confidence']:.2f}")
    return "Thank you! धन्यवाद!"


# Gradio keeps every photo in a temporary folder. Every 5 minutes, delete those older than 5.
with gr.Blocks(title="Fasal Doctor", delete_cache=(300, 300)) as demo:
    gr.Markdown(
        "# 🌿 Fasal Doctor / फ़सल डॉक्टर\n"
        "Photograph **one leaf** and see the three most likely answers.  \n"
        "**एक पत्ती** की फ़ोटो डालें और तीन सबसे संभावित जवाब देखें।"
    )
    gr.Markdown(f"{NOTE}\n\n{LIMITS}")
    last = gr.State()
    with gr.Row():
        with gr.Column():
            photo = gr.Image(type="pil", sources=["upload", "webcam"], label="Leaf / पत्ती")
            button = gr.Button("Check / जाँचें", variant="primary")
            gr.Examples(EXAMPLES, photo, label="Or try one of these (from the test split)")
        with gr.Column():
            top3 = gr.Label(label="Most likely / सबसे संभावित", num_top_classes=3)
            status = gr.Markdown()
            heatmap = gr.Image(label="Where the model looked (Grad-CAM)", interactive=False)
            gr.Markdown("**Was this right? / क्या यह सही था?**")
            with gr.Row():
                yes = gr.Button("Yes / हाँ")
                no = gr.Button("No / नहीं")
            thanks = gr.Markdown()
    gr.Markdown(
        "We keep only the guess and your yes or no. Photos are deleted within about 10 minutes. "
        "Example photos: PlantVillage (Mohanty et al., 2016), CC BY-SA 3.0."
    )

    button.click(check, photo, [top3, heatmap, status, last]).then(lambda: "", None, thanks)
    yes.click(lambda guess: send_feedback(guess, True), last, thanks)
    no.click(lambda guess: send_feedback(guess, False), last, thanks)

if __name__ == "__main__":
    try:
        predictor.load()  # now, so that the first visitor does not wait for it
    except Exception as exc:  # the page still opens, and `check` tries again
        log.warning("starting without a model: %s", exc)
    demo.launch(run_history=False)  # photos should not stay in a shared browser
