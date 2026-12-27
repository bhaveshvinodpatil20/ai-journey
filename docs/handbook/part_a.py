"""Part A: the overview, made to work alone as a swipe. The pages of 03, 05 and 07 are in bhavesh.py."""

from components import (
    APPS,
    MODULES,
    Flow,
    bars,
    columns,
    dumbbells,
    figure,
    hero,
    note,
    number,
    overview,
    page,
    plain,
    table,
    title,
)
from figures import cover_plots, rust_bars
from kit import HUB, PROJECTS, REPO, TYPES, qr, short_url, type_name


def cover():
    plots = cover_plots()
    strip = "".join(f'<i class="t-{k}"></i>' for k, _ in TYPES)
    plate = "".join(
        f'<div class="t-{PROJECTS[m][1]}">{plots[m]}<p data-n="label"><b>{m}</b>&ensp;{PROJECTS[m][0]}</p></div>'
        for m in MODULES
    )
    return f"""<section class="page t-nav" id="cover"><div class="strip">{strip}</div>
<div class="run"><span><b>AI Journey Handbook</b></span><span>Projects, theory and honest results</span></div>
<div class="count"><span class="d">8</span><span class="w">deep-learning apps</span></div>
<div class="count"><span class="d">1</span><span class="w">capstone prototype</span></div>
<p style="margin-top:18px;font-size:30px"><b>Hugging Face · built for India</b></p>
<p style="margin-top:6px;font-size:26px">Handwriting, crops, kolams, roads, Hinglish, the Constitution, speech and
tiffin routes, and a voice assistant for farmers that is not finished yet.</p>
<div class="fig" style="margin-top:22px"><div class="plate">{plate}</div>
<p class="cap"><b data-n="label">Figure A1.</b> One small plot per project, from its own data or results.
Letters: UCI Devanagari set, Acharya and Gyawali, CC BY <span data-n="label">4.0</span>.</p></div>
<div class="live pair" style="position:absolute;left:72px;right:72px;bottom:26px"><a href="{REPO}">{qr(REPO)}</a>
<div><p class="u" style="font-size:32px">Raj Patil and Bhavesh Patil</p>
<p class="cap">Left: code and notebooks<br><a href="{REPO}"><b data-n="label">{short_url(REPO)}</b></a></p>
<p class="cap right">Right: models and demos<br><a href="{HUB}"><b>{short_url(HUB)}</b></a></p></div>
<a href="{HUB}">{qr(HUB)}</a></div></section>"""


DOES = {
    "01": "Reads one handwritten Devanagari letter or digit",
    "02": "Spots crop disease from a photo of a leaf",
    "03": "Draws new kolam patterns on a dot grid",
    "04": "Finds potholes and cracks in road photos",
    "05": "Works out what a Hindi or Hinglish request asks for",
    "06": "Answers questions on the Constitution, with the Article",
    "07": "Turns spoken Hindi into text",
    "08": "Learns a good tiffin delivery round",
    "09": "Prototype: a voice assistant in Hindi for farmers",
}


def glance():
    rows = []
    for m in MODULES:
        name, colour, _, _, url, _ = PROJECTS[m]
        rows.append(
            (
                f'<b class="t-{colour}" style="color:var(--c)" data-n="label">{m}</b>',
                f"<b>{name}</b><br>{type_name(colour)}",
                f'{DOES[m]}<br><a href="{url}" data-n="label" style="color:var(--ink2)">{short_url(url).removeprefix("huggingface.co/spaces/")}</a>',
            )
        )
    blocks = [
        title(
            "The nine projects at a glance",
            "Eight apps with a running demo, published models and an honest report. The ninth is a prototype. "
            "All of them work on an Indian problem.",
        ),
        '<div class="roomy tight">'
        + table(
            "Table A1",
            "What we built. The grey lines link to the demos on huggingface.co/spaces.",
            ("", "Project and type", "What it does"),
            rows,
        )
        + "</div>",
        note(
            "Where the course comes in",
            "We followed Microsoft’s free AI-For-Beginners course. It gave us the topics. The problems, the data and the apps are our choice.",
        ),
    ]
    return page("glance", "nav", "Part A: Overview", "All projects", blocks, "README.md")


def overview_01():
    return overview(
        "01",
        "Which Devanagari letter or digit is this? Draw one,<br>and the app shows its three best guesses.",
        hero(98, "95.20%", "99.48%"),
        "Test accuracy, from our NumPy network to the CNN",
        "13,800 test images, 36 consonants and 10 digits",
        bars(
            [("MLP, written in NumPy", 663), ("CNN, in PyTorch", 72)],
            label_w=280,
            strong=(1,),
            row=54,
            shown="{:.0f}",
            alt="Mistakes of both models",
        ),
        "Mistakes on the 13,800 test images. Shorter is better.",
        "The first network has to learn each stroke again for every position. The CNN slides one small filter over the whole "
        "picture. But these are clean scans, and the same writers may be in training and test. In a classroom, expect less.",
        "01-akshar/README.md, Data and Results",
    )


def overview_02():
    return overview(
        "02",
        "Which disease is on this leaf? The app looks at one photo<br>of a corn, bell pepper, potato or tomato leaf.",
        hero(120, "98.6%", "28.8%"),
        "Accuracy on lab photos, then on photos from real fields",
        "EfficientNet-B0, tested on 4,235 lab and 1,380 field photos",
        rust_bars(),
        "Corn rust recognised in the lab photos, after we changed them.",
        "In our lab data, the corn rust photos have a black background. The model learned that background: it still "
        "says “rust” when the leaf is painted over. This is called shortcut learning. In the field it finds fewer "
        "than 10% of the rust photos. So the app is a lesson with a warning, not a tool to farm with.",
        "02-fasal-doctor/README.md and notebooks/03_evaluation.ipynb",
    )


def overview_04():
    rows = [("SSDLite", "", 0.297, 0.208), ("RT-DETRv2", "", 0.427, 0.179)]
    return overview(
        "04",
        "Where is the damage on this road? The app draws boxes<br>around potholes and three kinds of cracks.",
        hero(138, "0.208"),
        "mAP@0.5 on Indian roads, for the model we show first",
        "The best score is 1. It finds only about one in five damages",
        dumbbells(
            rows,
            ("Other countries", "India"),
            row=58,
            low=0.1,
            high=0.5,
            ticks=(0.1, 0.3, 0.5),
            digits=3,
            alt="mAP in other countries and in India",
        ),
        "Both models are weaker in India. The large one loses more.",
        "RT-DETRv2 is far better in five countries, and no better in India, the one we built it for. The gap there "
        "could be luck. So we show the small, fast model first. Neither is ready for real road surveys.",
        "04-sadak-suraksha/README.md, Results",
    )


def overview_06():
    rows = [
        ("Keywords (BM25)", "", 0.90, 0.00),
        ("Embeddings", "", 0.85, 0.67),
        ("Both, merged", "", 0.85, 0.67),
        ("Both + reranker", "", 0.93, 0.73),
    ]
    return overview(
        "06",
        "What does the Constitution say? Ask in English or Hindi,<br>and get an answer with the Article it comes from.",
        hero(138, "0.00", "0.73"),
        "Hindi Recall@5, from keyword search to our full search",
        "How often a right Article is in the first five. 15 questions",
        dumbbells(
            rows,
            ("English", "Hindi"),
            label_w=290,
            row=42,
            alt="Recall at 5 in English and Hindi for four searches",
        ),
        "Recall@5 of four searches, on questions that we wrote.",
        "Our text is in English, so a Hindi question shares no words with it. Embeddings compare meaning instead. "
        "The Hindi test is small: one question more or less moves the score a lot. The app is for learning, not legal advice.",
        "06-samvidhan-saathi/README.md, Results",
    )


def overview_08():
    rows = [
        ("Nearest stop", 45.0),
        ("GA, one plan", 44.9),
        ("GA, plans again", 44.1),
        ("DQN", 43.8),
    ]
    return overview(
        "08",
        "Which tiffin next? A dabbawala has 3 to 8 to deliver<br>before lunch, and the traffic jams keep moving.",
        hero(126, "30 ms", "0.6 ms", against=True),
        "Time per decision: genetic algorithm (GA), then DQN",
        "This GA plans again at every stop. DQN is a trained network",
        bars(rows, row=40, strong=(3,), shown="{:.1f}", alt="Average delivery time in minutes"),
        "Average delivery in minutes, with moving jams. Shorter is better.",
        "DQN thinks about 50 times faster, but it delivers no better: against this GA it is a tie. And 30 ms is still short. "
        "For a real job we would start with the GA, which needs no training. The city is a simulation, with made-up streets.",
        "08-dabbawala-dqn/README.md, Results",
    )


def overview_09():
    rows = [
        ("Intent understood", "0.90 or more", "0.903", "0.903"),
        ("Right source cited", "0.85 or more", "0.875", "<b>0.312</b>, missed"),
        ("Pilot with farmers", "5 to 10 users", "not done", "not done"),
    ]
    return overview(
        "09",
        "Ask a farming question aloud in Hindi, and hear the answer<br>in Hindi. <b>Status: a prototype, now frozen.</b>",
        hero(138, "10 of 10"),
        "Unsafe questions refused, such as pesticide doses",
        "On our own golden set. It helped us build, so expect less on new ones",
        table("", "", ("", "Target", "Private index", "Public index"), rows, numeric=(1, 2, 3)),
        "Three of our criteria. The public index has only 19 of 65 sections.",
        "The parts work, the product doesn’t yet. In our own test with the real Telegram, the bot answered every message with an error, so no "
        "farmer has tried it. Most official texts need permission before we may publish them. That is why the public app "
        "knows so little.",
        "09-kisan-mitra/README.md, Status and Results",
    )


def workflow():
    flow = (
        Flow(936, 330)
        .node("branch", 0, 23, 270, 92, "<b>Two branches</b><br>baseline, challenger")
        .node("pr", 333, 23, 270, 92, "<b>Pull request</b><br>small, clear commits")
        .node("review", 666, 0, 270, 62, "<b>Review:</b> one approval")
        .node("ci", 666, 76, 270, 62, "<b>CI:</b> lint, tests, apps")
        .node("merge", 666, 220, 270, 92, "<b>Rebase and merge</b><br>to a protected main")
        .node("hub", 333, 220, 270, 92, "<b>Hugging Face Hub</b><br>models with a version")
        .node("live", 0, 220, 270, 92, "<b>Space</b><br>the demo, for everyone", "solid")
        .edge("branch", "pr")
        .edge("pr", "review", shift=(-16, 0), via=((634, 53), (634, 31)))
        .edge("pr", "ci", shift=(16, 0), via=((634, 85), (634, 107)))
        .edge("ci", "merge", "bt")
        .edge("merge", "hub", "lr")
        .edge("hub", "live", "lr")
    )
    built = [
        (
            f'<b class="nb">{owner}</b>',
            *(
                ", ".join(
                    f'<span class="nb">{PROJECTS[m][0]}</span>'
                    for m in APPS
                    if PROJECTS[m][i] == owner
                )
                for i in (2, 3)
            ),
        )
        for owner in ("Raj Patil", "Bhavesh Patil")
    ]
    blocks = [
        title("How we built it together", "One of us builds a baseline, the other a challenger. Then we swap roles."),
        figure("Figure A11", flow.svg("From two branches to a demo"), "The normal way. The rules on GitHub ask for one approval and green checks."),
        table("Table A2", "Who built what. We split the capstone by component.", ("", "Baseline", "Challenger"), built),
        columns(
            plain("One notebook decides", "Both models meet in one shared notebook: same test data, same metric, same machine. The numbers decide which model ships."),
            plain("Teach-back", "Each of us explains the part that the other one built, in our own words. A project isn’t finished before both have."),
        ),
        note("How a demo goes live", "Models go to the Hub first, with a version tag, and the demo loads that version. So we can go back. Awaaz even deploys itself: after a merge, GitHub Actions uploads the app."),
    ]  # fmt: skip
    return page(
        "workflow",
        "nav",
        "Part A: Overview",
        "Teamwork",
        blocks,
        "README.md, CONTRIBUTING.md and docs/deploy-options.md",
    )


IDEAS = {
    "01": "softmax, cross-entropy and a CNN",
    "02": "transfer learning and Grad-CAM",
    "03": "VAEs and GANs",
    "04": "boxes, IoU and mAP",
    "05": "TF-IDF, embeddings and BERT",
    "06": "retrieval, reranking and RAG",
    "07": "Whisper, LoRA and word error rate",
    "08": "genetic algorithms and deep Q-learning",
}


def contents():
    def entry(colour, key, words, first, last=None):
        pages = f"{number(first)} to {number(last)}" if last else f"{number(first)}"
        return f'<a class="t-{colour}" href="#{first}"><span class="k">{key}</span><span>{words}</span><span class="p">{pages}</span></a>'

    rows = entry(
        "nav",
        "",
        "<b>Foundations:</b> neurons, backpropagation, CNNs, attention",
        "foundations-1",
        "foundations-4",
    )
    for m in APPS:
        name, colour, *_ = PROJECTS[m]
        rows += entry(colour, int(m), f"<b>{name}:</b> {IDEAS[m]}", f"{m}-concept", f"{m}-results")
    rows += entry(
        "cap",
        "9",
        "<b>Kisan Mitra:</b> the brief, the safety rules, an incident, a failure",
        "09-brief",
        "09-next",
    )
    rows += entry(
        "nav",
        "10",
        "<b>Engineering:</b> the Hub, Spaces, checks, licences",
        "engineering-1",
        "engineering-2",
    )
    rows += entry(
        "nav",
        "",
        "<b>Revision:</b> 15 interview questions with answers",
        "revision-1",
        "revision-3",
    )
    rows += entry("nav", "", "<b>Sources and numbers</b>", "sources")
    blocks = [
        title(
            "Read on for the deep dive",
            "Part B explains how each project works and what its results really say. It is for students who are "
            "learning deep learning or preparing for interviews.",
        ),
        f'<div class="toc" data-n="label">{rows}</div>',
        note(
            "Every project chapter has three pages",
            "First the <b>concept</b>, with a figure and a formula. Then the <b>system</b>: its pipeline, its data and the "
            "licence. Last the <b>results</b>, with limitations and one interview question. The capstone has five pages.",
        ),
    ]
    return page(
        "contents",
        "nav",
        "Part A: Overview",
        "Contents of Part B",
        blocks,
        "the chapters themselves",
    )


PAGES = {
    "cover": cover,
    "glance": glance,
    "A01": overview_01,
    "A02": overview_02,
    "A04": overview_04,
    "A06": overview_06,
    "A08": overview_08,
    "A09": overview_09,
    "workflow": workflow,
    "contents": contents,
}
