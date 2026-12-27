"""The chapters that Raj wrote: 01 Akshar, 02 Fasal Doctor, 04 Sadak Suraksha, 06 Samvidhan Saathi, 08 Dabbawala DQN."""

import math

from components import (
    Flow,
    bars,
    chapter,
    columns,
    dumbbells,
    equation,
    facts,
    figure,
    frac,
    group,
    label,
    live_line,
    mi,
    mn,
    mo,
    note,
    plain,
    sub,
    sup,
    table,
    title,
    total,
)
from figures import city, letters
from kit import arrow, svg

SPACE = "<mspace width='.15em'></mspace>"

# ---- 01 Akshar ----


def scores_to_shares():
    """Illustrative: three scores, their softmax, computed here."""
    names, scores = ("ब", "व", "क"), (3.0, 2.0, 0.0)
    whole = sum(math.exp(z) for z in scores)
    body = label(120, 20, "Scores", 600) + label(560, 20, "Probabilities", 600)
    for i, (name, z) in enumerate(zip(names, scores, strict=True)):
        y, share = 62 + i * 50, math.exp(z) / whole
        body += f'<text x="20" y="{y + 9}" font-size="30" font-weight="600" fill="var(--navy)">{name}</text>'
        body += f'<rect x="120" y="{y - 12}" width="{max(z * 80, 2)}" height="24" fill="var(--c)" opacity=".42"/>'
        body += label(132 + z * 80, y + 8, f"{z:.1f}", kind="made-up")
        body += (
            f'<rect x="560" y="{y - 12}" width="{share * 280:.1f}" height="24" fill="var(--c)"/>'
        )
        body += label(572 + share * 280, y + 8, f"{share:.2f}", 700, kind="made-up")
    body += arrow([(424, 112), (530, 112)], "var(--navy)", 2, 10) + label(
        477, 98, "softmax", anchor="middle"
    )
    return svg(936, 184, body, label="Scores become probabilities")


def concept_01():
    p, y = mi("p"), mi("y")
    blocks = [
        title("From scores to one letter", "The last layer gives one score per letter. Softmax turns the scores into probabilities, and the loss looks only at the right one."),
        figure("Figure 1.1", scores_to_shares(), "Illustrative, made-up scores. A lead of one point makes ब almost three times as likely as व."),
        columns(
            equation("1.1", mi("L"), mo("="), mo("−"), mi("log"), SPACE, sub(p, y)),
            "<p><b>Cross-entropy.</b> p with a small y is the probability of the right letter. If the model is sure and right, the loss is near zero. If it is sure and wrong, the loss is huge.</p>",
            "400px 1fr", rule=True, align="center",
        ),
        columns(
            equation("1.2", frac(group(mo("∂"), mi("L")), group(mo("∂"), sub(mi("z"), mi("i")))), mo("="), sub(p, mi("i")), mo("−"), sub(y, mi("i"))),
            "<p><b>Its slope is simple:</b> what the model said minus the truth. This is where our own backpropagation starts.</p>",
            "400px 1fr", rule=True, align="center",
        ),
        plain("Two ways to look at a picture", "The first network (an MLP) gets the picture as one long list of pixels. Move the letter a little, and nearly every input changes. The CNN keeps the picture as a picture, and slides small filters over it."),
        columns(
            note("In our project", "We turned, moved and zoomed the training letters a little. We never mirrored them, because a mirrored letter is not a letter."),
            note("Common mistake", "Reading a softmax value as a promise. A network can say 99% and be wrong.".replace("99%", '<span data-n="made-up">99%</span>')),
        ),
    ]  # fmt: skip
    return chapter("01", "concept", blocks, "01-akshar/README.md and MODEL_CARD.md")


def project_01():
    flow = (
        Flow(936, 270)
        .node("raw", 0, 0, 280, 92, "<b>UCI Devanagari set</b><br>92,000 images")
        .node("split", 328, 0, 280, 92, "<b>Fixed split</b><br>13 copies left out")
        .node("train", 656, 0, 280, 92, "<b>Two networks</b><br>NumPy and PyTorch")
        .node("eval", 656, 170, 280, 92, "<b>Shared test</b><br>13,800 images")
        .node("hub", 328, 170, 280, 92, "<b>CNN on the Hub</b><br>1.18 MB")
        .node("app", 0, 170, 280, 92, "<b>Static page</b><br>runs in the browser", "solid")
        .edge("raw", "split")
        .edge("split", "train")
        .edge("train", "eval", "bt")
        .edge("eval", "hub", "lr")
        .edge("hub", "app", "lr")
    )
    blocks = [
        title("How Akshar works", "A primary-school teacher checks handwriting for hours every week. We asked how far a small network can help."),
        figure("Figure 1.2", flow.svg("Pipeline of Akshar"), "From the dataset to a page that needs no server."),
        columns(
            f'<div style="padding-top:8px">{letters()}</div>',
            "<p>Three letters from the set, as the network sees them: 32 x 32 grey pixels.</p>",
            "330px 1fr", align="center",
        ),
        facts((
            ("Data", "Letters by Acharya and Gyawali (2015): 36 consonants and 10 digits, no vowels"),
            ("Split", "68,987 for training, 9,200 for validation, 13,800 for the test"),
            ("CNN", "Three blocks of 3 x 3 filters, 292,814 weights, 9 minutes of training"),
            ("Licence", "Data CC BY 4.0, our code and models MIT"),
        )),
        plain("Why a page and not a server", "The CNN is so small that the phone can run it. The picture is never sent to us. On 2,300 test images the browser gave the same answer as our Python code every time."),
        live_line("01"),
    ]  # fmt: skip
    return chapter("01", "project", blocks, "01-akshar/README.md and MODEL_CARD.md")


def results_01():
    rows = [
        ("Test accuracy", "95.20%", "<b>99.48%</b>"),
        ("Mistakes on 13,800 images", "663", "<b>72</b>"),
        ("Worst letter", "ध, 89.3%", "ब, 97.3%"),
        ("Weights", "548,398", "<b>292,814</b>"),
        ("Time for one image (p95)", "<b>24.0 ms</b>", "29.6 ms"),
    ]
    blocks = [
        title("Nine times fewer mistakes", size=50),
        table("Table 1.1", "Both networks on the same test images, on a laptop CPU.", ("", "MLP in NumPy", "CNN in PyTorch"), rows, numeric=(1, 2)),
        columns(
            plain("How to read it", "The CNN has about half the weights and makes far fewer mistakes. What is left are letters that look alike: ब read as व. p95: nearly all images are at least this fast."),
            plain("Limitations", "The set doesn’t say who wrote what, so the same people may be in training and test. We never tried photos of children’s sheets, and no teacher has used the app."),
        ),
        columns(
            figure("Figure 1.3", bars([("Caught", 59), ("Missed", 13)], w=450, label_w=110, row=48, shown="{:.0f}", alt="Mistakes caught by the warning"), "The app asks for a second look below 95% confidence. That catches 59 of the 72 mistakes."),
            plain("Why the CNN wins", "The first network has to learn each stroke again for every position. The CNN slides one small filter over the whole picture. It is 6 ms slower, which nobody will notice."),
            "450px 1fr", rule=True,
        ),
        note("Built by hand first", "The baseline uses no PyTorch and no autograd. We wrote the forward pass, the gradients and SGD, and checked the gradients numerically before training. So 95.20% was a solid mark for the CNN to beat."),
    ]  # fmt: skip
    return chapter("01", "results", blocks, "01-akshar/README.md, Results and Deployment report")


# ---- 02 Fasal Doctor ----


def concept_02():
    flow = (
        Flow(936, 236)
        .node("net", 0, 20, 250, 92, "<b>ImageNet network</b><br>knows edges, textures", "pale")
        .node("head", 343, 20, 250, 92, "<b>Step 1</b><br>train a new last layer")
        .node("tune", 686, 20, 250, 92, "<b>Step 2</b><br>also the last three blocks")
        .node("cam", 686, 152, 250, 78, "<b>Grad-CAM</b><br>where did it look?", "solid")
        .edge("net", "head")
        .edge("head", "tune")
        .edge("tune", "cam", "bt")
    )
    a, k = sup(mi("A"), mi("k")), mi("k")
    blocks = [
        title("Borrow a network, then question it", "Transfer learning starts from a network that already sees well. Grad-CAM shows which part of the photo it used."),
        figure("Figure 2.1", flow.svg("Transfer learning in two steps, then Grad-CAM"), "First only the new layer learns. Then the last blocks may change too, more slowly."),
        columns(
            equation("2.1", sub(mi("α"), k), mo("="), frac(mn(1), mi("Z")), total(group(mi("i"), mo(","), mi("j"))), frac(group(mo("∂"), mi("y")), group(mo("∂"), "<msubsup><mi>A</mi><mrow><mi>i</mi><mi>j</mi></mrow><mi>k</mi></msubsup>"))),
            "<p><b>How much does map k matter?</b> Average the slope of the class score y over all places of the feature map A.</p>",
            "440px 1fr", rule=True, align="center",
        ),
        columns(
            equation("2.2", mi("heat"), mo("="), mi("ReLU"), mo("("), total(k), sub(mi("α"), k), a, mo(")"), size=35),
            "<p><b>Grad-CAM.</b> Add up the maps with these weights and keep only what speaks for the class.</p>",
            "440px 1fr", rule=True, align="center",
        ),
        plain("Shortcut learning", "A network takes the easiest way to the right answer. If every photo of one disease has the same background, the background is easier than the spots. The score stays high until the background changes."),
        columns(
            note("In our project", "Accuracy didn’t show the problem. Six Grad-CAM pictures did: the heat was on the empty background."),
            note("Common mistake", "Splitting photos at random. We had about four photos of every leaf, so 98% of the test leaves would also be in training."),
        ),
    ]  # fmt: skip
    return chapter(
        "02", "concept", blocks, "02-fasal-doctor/README.md, Results and What we learned"
    )


def project_02():
    flow = (
        Flow(936, 270)
        .node("lab", 0, 0, 280, 92, "<b>PlantVillage</b><br>25,915 lab photos")
        .node("split", 328, 0, 280, 92, "<b>Split by leaf</b><br>not by photo")
        .node("train", 656, 0, 280, 92, "<b>Two networks</b><br>scratch, pre-trained")
        .node("field", 0, 170, 280, 92, "<b>PlantDoc</b><br>1,380 field photos")
        .node("eval", 328, 170, 280, 92, "<b>Two tests</b><br>lab and field")
        .node("app", 656, 170, 280, 92, "<b>Static page</b><br>with a warning", "solid")
        .edge("lab", "split")
        .edge("split", "train")
        .edge("train", "eval", "bt", via=((796, 131), (468, 131)))
        .edge("field", "eval")
        .edge("eval", "app")
    )
    blocks = [
        title("How Fasal Doctor works", "A farmer takes a photo of a sick leaf. The app names the most likely disease in English and Hindi, and shows where it looked."),
        figure("Figure 2.2", flow.svg("Pipeline of Fasal Doctor"), "The field photos are only for the test. We never train or tune on them."),
        facts((
            ("Lab data", "PlantVillage: four crops, 19 classes, every leaf on a plain background"),
            ("Field data", "PlantDoc: photos from the internet, 15 of our classes"),
            ("Left out", "143 near-duplicates and 581 neighbours of held-out photos"),
            ("Licence", "PlantVillage CC BY-SA 3.0, so our weights are too. PlantDoc CC BY 4.0"),
        )),
        plain("Share-alike goes along", "The training photos may be used by anyone who shares under the same terms. We pass that on to the trained weights. The field photos belong to many people, so we show none of them."),
        note("What the farmer should do", "Not spray because of this app. The page says it, and names the local Krishi Vigyan Kendra, the farm advice centre."),
        live_line("02"),
    ]  # fmt: skip
    return chapter("02", "project", blocks, "02-fasal-doctor/README.md, Data")


def results_02():
    rows = [
        ("CNN from scratch", "96.15%", "17.5%", "0.145", "17 ms"),
        ("MobileNetV3, frozen", "92.59%", "25.7%", "0.220", "23 ms"),
        ("EfficientNet-B0", "98.63%", "28.8%", "0.253", "26 ms"),
    ]
    crops = [
        ("Corn", "", 97.3, 32.8),
        ("Bell pepper", "", 99.7, 34.4),
        ("Potato", "", 99.1, 29.4),
        ("Tomato", "", 98.8, 25.5),
    ]
    blocks = [
        title("Great in the lab, lost in the field", size=50),
        table("Table 2.1", "Lab: 19 classes. Field: the 15 classes that PlantDoc has.", ("Model", "Lab<br>accuracy", "Field<br>accuracy", "Field<br>macro-F1", "CPU time<br>(p95)"), rows, best=(2,), numeric=(1, 2, 3, 4)),
        columns(
            plain("How to read it", "Always naming the most common field class gives 13.3%. So the best model learned something, but about 7 of 10 answers are wrong. The pre-trained features travel better than our own."),
            plain("Limitations", "Its confidence doesn’t help: when it is at least 95% sure, it is right 44% of the time in the field. It calls half of the healthy tomato leaves “late blight”."),
        ),
        columns(
            figure("Figure 2.3", dumbbells(crops, ("Lab", "Field"), 520, 140, 42, 0, 100, (0, 50, 100), 1, alt="Accuracy per crop in the lab and in the field"), "Accuracy of EfficientNet-B0 for each crop, in percent."),
            plain("What Grad-CAM showed", "Accuracy didn’t show the problem. Six Grad-CAM pictures did: on the rust photo, the heat was on the empty background. Next, we would train on photos from real fields."),
            "520px 1fr", rule=True,
        ),
        note("What this means for users", "The demo says that it is not expert advice, and sends people to their local Krishi Vigyan Kendra. A score from lab photos says little about a farm: ours fell to 28.8%."),
    ]  # fmt: skip
    return chapter("02", "results", blocks, "02-fasal-doctor/README.md, Results")


# ---- 04 Sadak Suraksha ----


def overlap():
    """Illustrative: two boxes with an IoU of about one half, and a clear miss."""
    body = ""
    for x0, dx, dy in ((0, 40, 18), (456, 104, 58)):
        w, h = 220, 130
        ix, iy = w - dx, h - dy
        share = ix * iy / (2 * w * h - ix * iy)
        body += f'<rect x="{x0 + dx}" y="{10 + dy}" width="{ix}" height="{iy}" fill="var(--c)" opacity=".3"/>'
        body += f'<rect x="{x0}" y="10" width="{w}" height="{h}" fill="none" stroke="var(--navy)" stroke-width="3"/>'
        body += f'<rect x="{x0 + dx}" y="{10 + dy}" width="{w}" height="{h}" fill="none" stroke="var(--c)" stroke-width="3" stroke-dasharray="9 6"/>'
        right = x0 + w + dx + 16
        body += label(right, 76, f"IoU {share:.2f}", 700, kind="made-up")
        body += label(right, 106, "found" if share >= 0.5 else "missed")
    return svg(936, 204, body, label="Two pairs of boxes with different overlap")


def concept_04():
    a, b = mi("A"), mi("B")
    blocks = [
        title("Is this box good enough?", "A detector must say what it sees and where. So we need a number for how well two boxes agree."),
        figure("Figure 4.1", overlap(), "Illustrative. Solid: the real damage. Dashed: the model’s box. From one half on, it counts as found."),
        columns(
            equation("4.1", mi("IoU"), mo("="), frac(group(mo("|"), a, mo("∩"), b, mo("|")), group(mo("|"), a, mo("∪"), b, mo("|")))),
            "<p><b>Intersection over union.</b> The shared area divided by the whole area. One is a perfect fit, zero is no overlap.</p>",
            "400px 1fr", rule=True, align="center",
        ),
        columns(
            equation("4.2", mi("mAP"), mo("="), frac(mn(1), mi("C")), total(mi("c")), sub(mi("AP"), mi("c"))),
            "<p><b>Mean average precision.</b> AP rewards a class for finding much damage with few false alarms. mAP is the mean over the C classes.</p>",
            "400px 1fr", rule=True, align="center",
        ),
        columns(
            plain("SSDLite: many guesses", "Thousands of fixed boxes, called anchors, each try to fit. Many find the same pothole, so a last step (NMS) keeps the best box and deletes its rivals."),
            plain("RT-DETRv2: one list", "A transformer writes one finished list of boxes. In training, each real damage is matched with exactly one of them. So it needs neither anchors nor NMS."),
            rule=True,
        ),
        note("In our project", "The standard anchors fitted only 18% of our potholes. We made them smaller and flatter, and then 43% had one that fits. Look at your boxes before you train."),
    ]  # fmt: skip
    return chapter("04", "concept", blocks, "04-sadak-suraksha/README.md and MODEL_CARD_SSDLITE.md")


def project_04():
    flow = (
        Flow(936, 270)
        .node("raw", 0, 0, 280, 92, "<b>RDD2022</b><br>38,385 labelled photos")
        .node("clean", 328, 0, 280, 92, "<b>Remove copies</b><br>1,533 near-duplicates")
        .node("train", 656, 0, 280, 92, "<b>Two detectors</b><br>SSDLite, RT-DETRv2")
        .node("eval", 656, 170, 280, 92, "<b>Two tests</b><br>India, other countries")
        .node("onnx", 328, 170, 280, 92, "<b>Browser files</b><br>4.6 and 40.5 MB")
        .node("app", 0, 170, 280, 92, "<b>Static page</b><br>both models", "solid")
        .edge("raw", "clean")
        .edge("clean", "train")
        .edge("train", "eval", "bt")
        .edge("eval", "onnx", "lr")
        .edge("onnx", "app", "lr")
    )
    blocks = [
        title("How Sadak Suraksha works", "Road photos from six countries go in. The question that matters is only one: does it work in India?"),
        figure("Figure 4.2", flow.svg("Pipeline of Sadak Suraksha"), "One model per builder, the same photos and the same test."),
        facts((
            ("Data", "RDD2022 by Arya and others: photos from cars, motorbikes, a drone and Street View"),
            ("India", "7,706 photos with 3,187 potholes, but only 68 transverse cracks"),
            ("Training", "21,455 photos; 20% of them show clean roads"),
            ("Licence", "Data CC BY-SA 4.0, so our weights are too"),
        )),
        plain("The copy with the wrong potholes", "We first wanted to use a handy copy from the Hub. Its “potholes” were repaired patches and worn lines. The real potholes had been dropped. We noticed because its counts did not match the paper: 1,372 in India instead of 3,187."),
        note("A licence decided the models", "The popular YOLO package is under AGPL. As we read it, whoever runs a service with it must share the service’s code. So we compared two detectors with permissive licences."),
        live_line("04"),
    ]  # fmt: skip
    return chapter(
        "04",
        "project",
        blocks,
        "04-sadak-suraksha/README.md, Data; the licence decision in docs/adr",
    )


def results_04():
    rows = [
        ("India, mAP@0.5", "<b>0.208</b>", "0.179"),
        ("Other countries, mAP@0.5", "0.297", "<b>0.427</b>"),
        ("Potholes found in India", "14%", "<b>21%</b>"),
        ("Clean photos with a false alarm", "<b>4%</b>", "11%"),
        ("Browser file", "<b>4.6 MB</b>", "40.5 MB"),
        ("In a browser, about", "<b>0.1 s</b>", "1.4 s"),
    ]
    classes = [
        ("Alligator", "", 0.488, 0.353),
        ("Pothole", "", 0.175, 0.230),
        ("Longitudinal", "", 0.089, 0.119),
    ]
    blocks = [
        title("The big model does not win at home", size=50),
        table("Table 4.1", "Both detectors on the same test photos.", ("", "SSDLite", "RT-DETRv2"), rows, numeric=(1, 2)),
        columns(
            plain("How to read it", "Abroad, the lead of RT-DETRv2 is far more than luck. In India the gap is so small that it could be chance. So we show the small, fast model first and offer the large one next to it."),
            plain("Limitations", "Both find only about one in five damages in India. Small potholes get lost. Shadows and oil drops cause false alarms. Wet roads are untested."),
        ),
        columns(
            figure("Figure 4.3", dumbbells(classes, ("SSDLite", "RT-DETRv2"), 520, 170, 46, -0.1, 0.6, (0, 0.3, 0.6), 3, alt="Average precision per class in India"), "AP@0.5 in India. With only 13 transverse cracks in the test, we leave that class out here."),
            plain("Not every false alarm is one", "We looked at all 71 Indian photos without a label where RT-DETRv2 raised an alarm. About 20 show real damage that nobody had labelled. Boxes that fit badly are more than half of all false alarms."),
            "520px 1fr", rule=True,
        ),
        note("An average can hide the number you need", "Over all countries together RT-DETRv2 wins clearly. Only the India test showed that for our purpose it doesn’t: on a phone it is no better, and nine times larger."),
    ]  # fmt: skip
    return chapter("04", "results", blocks, "04-sadak-suraksha/README.md, Results")


# ---- 06 Samvidhan Saathi ----


def concept_06():
    flow = (
        Flow(936, 214)
        .node("q", 0, 61, 170, 92, "<b>Question</b><br>Hindi or English")
        .node("bm", 230, 0, 210, 84, "<b>BM25</b><br>same words")
        .node("e5", 230, 130, 210, 84, "<b>Embeddings</b><br>same meaning")
        .node("rrf", 500, 61, 180, 92, "<b>Merge</b><br>and rerank")
        .node("llm", 740, 61, 196, 92, "<b>Answer</b><br>with [Art. N]", "solid")
        .edge("q", "bm", via=((200, 107), (200, 42)))
        .edge("q", "e5", via=((200, 107), (200, 172)))
        .edge("bm", "rrf", shift=(0, -14), via=((470, 42), (470, 93)))
        .edge("e5", "rrf", shift=(0, 14), via=((470, 172), (470, 121)))
        .edge("rrf", "llm")
    )
    tf, k1 = mi("f"), sub(mi("k"), mn(1))
    blocks = [
        title("Search first, then write", "A language model alone may invent a law. In retrieval-augmented generation (RAG), it may only answer from texts that a search has found."),
        figure("Figure 6.1", flow.svg("Retrieval-augmented generation"), "Two searches with different strengths, one merged list, one answer with its source."),
        columns(
            equation("6.1", mi("s"), mo("="), total(mi("w")), mi("idf"), mo("("), mi("w"), mo(")"), mo("·"), frac(group(tf, mo("("), k1, mo("+"), mn(1), mo(")")), group(tf, mo("+"), k1, SPACE, mi("ℓ"))), size=34),
            "<p><b>BM25.</b> A rare word (high idf) counts more. Repeating it, f times, helps less and less. ℓ holds long texts back.</p>",
            "460px 1fr", rule=True, align="center",
        ),
        columns(
            equation("6.2", mi("RRF"), mo("="), total(mi("lists")), frac(mn(1), group(mn(60), mo("+"), mi("rank"))), size=34),
            "<p><b>Reciprocal rank fusion.</b> It uses only the places in both lists. So we never compare a BM25 score with a cosine.</p>",
            "460px 1fr", rule=True, align="center",
        ),
        plain("What the reranker adds", "Embeddings turn the question and the Article into two vectors, made apart. A reranker reads both together. That is slower but sharper, so it only sorts the best 20."),
        columns(
            note("In our project", "When search put a right Article in front of the model, it cited one in 44 of 48 answers. When it didn’t: never."),
            note("Common mistake", "Blaming the language model. 7 of our 11 wrong answers began with a search that missed."),
        ),
    ]  # fmt: skip
    return chapter("06", "concept", blocks, "06-samvidhan-saathi/README.md and MODEL_CARD.md")


def project_06():
    flow = (
        Flow(936, 270)
        .node("pdf", 0, 0, 280, 92, "<b>Official PDF</b><br>506 Articles, Preamble")
        .node("check", 328, 0, 280, 92, "<b>Compare</b><br>with the Hub copy")
        .node("chunk", 656, 0, 280, 92, "<b>Cut at clauses</b><br>628 chunks")
        .node("index", 656, 170, 280, 92, "<b>Search index</b><br>words and vectors")
        .node("llm", 328, 170, 280, 92, "<b>Qwen3.5-4B</b><br>answers with citations")
        .node("app", 0, 170, 280, 92, "<b>ZeroGPU Space</b><br>two modes", "solid")
        .edge("pdf", "check")
        .edge("check", "chunk")
        .edge("chunk", "index", "bt")
        .edge("index", "llm", "lr")
        .edge("llm", "app", "lr")
    )
    blocks = [
        title("How Samvidhan Saathi works", "It answers questions about the Constitution of India, in English or Hindi, and shows the Article it used."),
        figure("Figure 6.2", flow.svg("Pipeline of Samvidhan Saathi"), "We index the official words, not the copy."),
        facts((
            ("Text", "Official PDF of the Legislative Department, as on 10 September 2026"),
            ("Copy", "A JSON version on the Hub, used only for the list of Articles"),
            ("Licence", "Publishing an Act is allowed with original matter (Copyright Act, 1957). The Hub copy is CC BY 4.0"),
            ("Test", "60 questions by us; 5 of them are off-topic on purpose"),
        )),
        plain("Check the text before you index it", "Only 372 of the 506 Articles in the copy had the same words as the official text. Some had lost whole clauses, others had footnotes mixed in. A perfect search would have quoted a wrong law."),
        note("Two modes in one app", "“Quote only” shows the best Article word for word. It needs no GPU and can’t make anything up. RAG is the default, because it reads Hindi and says no to off-topic questions."),
        live_line("06"),
    ]  # fmt: skip
    return chapter("06", "project", blocks, "06-samvidhan-saathi/README.md, Data")


def results_06():
    search = [
        ("BM25 (keywords)", "0.90", "0.00", "0.73", "0.00", "1 ms"),
        ("Dense (e5 embeddings)", "0.85", "0.67", "0.72", "0.61", "12 ms"),
        ("Hybrid (both)", "0.85", "0.67", "0.78", "0.61", "11 ms"),
        ("Hybrid + reranker", "0.93", "0.73", "0.83", "0.70", "1.5 s"),
    ]
    answers = [
        ("English", "", 0.62, 0.85),
        ("Hindi", "", 0.00, 0.67),
        ("Off-topic", "", 0.40, 1.00),
    ]
    blocks = [
        title("Keywords find nothing in Hindi", size=50),
        table("Table 6.1", "Search on 55 questions that we wrote: 40 in English, 15 in Hindi.", ("Search", "Recall@5<br>English", "Recall@5<br>Hindi", "MRR<br>English", "MRR<br>Hindi", "CPU time"), search, best=(3,), numeric=(1, 2, 3, 4, 5)),
        columns(
            plain("How to read it", "Recall@5: how often a right Article is in the first five. MRR rewards a right Article near the top. BM25 matches words, and a Hindi question shares none with the English text."),
            plain("Limitations", "The test is small: in Hindi the reranker’s gain is one question. “Lok Sabha” is not in the English text, so search misses it. Our hand check of 30 answers is still open."),
        ),
        columns(
            figure("Figure 6.3", dumbbells(answers, ("Quote only", "RAG"), 500, 162, 44, 0.0, 1.0, (0, 0.5, 1), alt="Share of right answers, quoting only and with RAG"), "Cites a right Article, or refuses if off-topic. RAG: search, then a language model answers."),
            plain("The search decides", "With a right Article in front of it, the model cited one in 44 of 48 answers. Without it, never. 7 of the 11 wrong answers began with a search that missed."),
            "500px 1fr", rule=True,
        ),
        note("The bar was set before the test", "The reranker goes in only if it adds 5 points of Recall@5 in both languages. It added 7.5 and 6.7. It reads the question and the Article together, and does not compare two vectors made apart."),
    ]  # fmt: skip
    return chapter("06", "results", blocks, "06-samvidhan-saathi/README.md, Results")


# ---- 08 Dabbawala DQN ----


def concept_08():
    flow = (
        Flow(936, 236)
        .node("act", 0, 0, 250, 88, "<b>Choose a tiffin</b><br>the best, or at random")
        .node("world", 343, 0, 250, 88, "<b>The city</b><br>minutes and a reward")
        .node("buffer", 686, 0, 250, 88, "<b>Replay buffer</b><br>old decisions, mixed")
        .node("target", 343, 148, 250, 88, "<b>Target network</b><br>an older copy", "pale")
        .node("net", 686, 148, 250, 88, "<b>Q-network</b><br>learns from a batch", "solid")
        .edge("act", "world")
        .edge("world", "buffer")
        .edge("buffer", "net", "bt")
        .edge("target", "net")
        .edge("net", "act", "bb", via=((811, 252), (125, 252)))
    )
    flow.h = 262
    q, s, a = mi("Q"), mi("s"), mi("a")
    s2, a2 = "<msup><mi>s</mi><mo>′</mo></msup>", "<msup><mi>a</mi><mo>′</mo></msup>"
    blocks = [
        title("Learn what a choice is worth", "Q says how good a choice is, counting everything that follows. For a small world, a table is enough. For a city, a network has to guess."),
        figure("Figure 8.1", flow.svg("The loop of deep Q-learning"), "Mixed old decisions and a slow copy keep the learning calm."),
        columns(
            equation("8.1", mi("y"), mo("="), mi("r"), mo("+"), mi("γ"), SPACE, f"<munder><mi>max</mi>{a2}</munder>", SPACE, sub(q, mi("old")), mo("("), s2, mo(","), a2, mo(")")),
            "<p><b>The target.</b> The reward now, plus the best that the older copy expects from the next state.</p>",
            "460px 1fr", rule=True, align="center",
        ),
        columns(
            equation("8.2", mi("L"), mo("="), mi("loss"), SPACE, mo("("), mi("y"), mo("−"), q, mo("("), s, mo(","), a, mo(")"), mo(")")),
            "<p><b>The loss.</b> Move the guess Q(s, a) towards the target y. γ says how much the future counts; our days are short, so we use no discount.</p>",
            "460px 1fr", rule=True, align="center",
        ),
        plain("The rival: a genetic algorithm", "Write a round as a list of stops. Start with many random lists. Keep the good ones, combine two of them, swap a few stops, and repeat. Nothing is learned for tomorrow: every day starts from zero."),
        columns(
            note("In our project", "Double DQN cures promises that are too high. Ours were already right to within half a point, so it did not help."),
            note("Common mistake", "Using a Q-table for everything. With 8 tiffins there are up to 10⁴⁶ states, and it never meets one twice.".replace("10⁴⁶", '<span data-n="label">10⁴⁶</span>')),
        ),
    ]  # fmt: skip
    return chapter("08", "concept", blocks, "08-dabbawala-dqn/README.md and MODEL_CARD.md")


def project_08():
    rewards = [
        ("Walk one cell", "1", "a little, for every tiffin still waiting"),
        ("Walk through a traffic jam", "1 + 4", "the same for each minute"),
        ("Slip on a street with potholes", "+ 5", "the same"),
        ("Deliver within 60 minutes", "0", "plus 20, shared by all tiffins"),
        ("Deliver later", "0", "minus 20, shared by all tiffins"),
    ]
    key = (
        "<h2>The city</h2><p>A grid of 12 x 12 cells. The railway (dark) cuts it in two, and only three bridges cross it. The "
        "square is the station, where the round starts. Streets with potholes are brown. Three jams move, one cell every 3 minutes.</p>"
    )
    blocks = [
        title("How the delivery round works", "A dabbawala fetches 3 to 8 tiffins at their homes and brings them to offices before lunch. What is the best order?"),
        columns(figure("Figure 8.2", city(), "Our made-up city, from the simulator."), key, "430px 1fr", align="center"),
        table("Table 8.1", "What happens, and what the agent feels.", ("Event", "Minutes", "Reward"), rewards),
        facts((
            ("State", "89 numbers: the day, each tiffin, the jams and where they are going"),
            ("Action", "Which tiffin next. A navigator then walks the fastest way"),
            ("Training", "57,600 simulated days for each network, about 7 minutes"),
            ("Licence", "No dataset needed. The simulator and the models are ours (MIT)"),
        )),
        note("A fair race", "Everything that chance decides is drawn before the day starts. So every agent plays exactly the same 500 test days, with the same jams and the same slips."),
        live_line("08"),
    ]  # fmt: skip
    return chapter(
        "08", "project", blocks, "08-dabbawala-dqn/README.md, MODEL_CARD.md and src/dqn.py"
    )


def results_08():
    rows = [
        ("No jams", "34.2", "<b>32.2</b>", "32.4", "35.6"),
        ("Jams stand still", "44.9", "<b>42.1</b>", "42.2", "45.0"),
        ("Jams move", "45.0", "44.9", "44.1", "<b>43.8</b>"),
        ("Time per decision", "0.3 ms", "6 to 11 ms", "24 to 31 ms", "0.6 ms"),
    ]
    late = [
        ("Nearest stop", 57.7),
        ("GA, one plan", 59.1),
        ("GA, plans again", 62.4),
        ("DQN", 61.9),
    ]
    blocks = [
        title("Where you can calculate, calculate", size=50),
        table("Table 8.2", "Average delivery in minutes, over 3, 5 and 8 tiffins. GA: genetic algorithm.", ("", "Nearest<br>stop", "GA,<br>one plan", "GA, plans<br>again", "DQN"), rows, numeric=(1, 2, 3, 4)),
        columns(
            plain("How to read it", "If traffic can be predicted, a plan wins. When the jams move, DQN beats the fixed plan by 0.4 to 1.4 minutes. Against a GA that plans again at every stop, it is a tie."),
            plain("Limitations", "It is a simulation with a made-up city. The network never saw calm days in training. And a simple rule, “go to the nearest stop”, is never more than 1.7 minutes behind."),
        ),
        columns(
            figure("Figure 8.3", bars(late, w=480, label_w=180, row=40, strong=(2, 3), vmax=80, shown="{:.1f}%", alt="Tiffins on time"), "Tiffins on time with 8 of them, moving jams and a chance of 0.1 to slip."),
            plain("Which one we would use", "The demo shows DQN, because a network of 210 kB answers at once. For a real job with 8 stops we would start with the GA that plans again. It is just as good and needs no training."),
            "480px 1fr", rule=True,
        ),
        note("Seeing the traffic isn’t knowing where it goes", "The network sees the direction of each jam and has learned to use it. If we lie to it about the directions, it loses 0.4 to 1.4 minutes."),
    ]  # fmt: skip
    return chapter("08", "results", blocks, "08-dabbawala-dqn/README.md, Results")


PAGES = {
    "01-concept": concept_01,
    "01-project": project_01,
    "01-results": results_01,
    "02-concept": concept_02,
    "02-project": project_02,
    "02-results": results_02,
    "04-concept": concept_04,
    "04-project": project_04,
    "04-results": results_04,
    "06-concept": concept_06,
    "06-project": project_06,
    "06-results": results_06,
    "08-concept": concept_08,
    "08-project": project_08,
    "08-results": results_08,
}
