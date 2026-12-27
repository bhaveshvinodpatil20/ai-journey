"""The pages that Bhavesh wrote: 03 Kolam Kala, 05 Bhasha Bodh and 07 Awaaz, in Part A and Part B."""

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
    hero,
    live_line,
    mi,
    mn,
    mo,
    note,
    overview,
    plain,
    sub,
    sup,
    table,
    title,
)
from figures import kolam_rows
from kit import arrow, svg

NORM = '<mrow><mo form="prefix" stretchy="false">|</mo><mi>{}</mi><mo form="postfix" stretchy="false">|</mo></mrow>'
SPACE = "<mspace width='.15em'></mspace>"

# ---- Part A ----


def overview_03():
    rows = [
        ("Same after a turn", "", 15.2, 79.3),
        ("Closed loops", "", 94.4, 76.3),
        ("Dots on the grid", "", 95.1, 79.5),
        ("All three rules", "", 14.0, 60.7),
    ]
    return overview(
        "03",
        "Can a network draw a new kolam? The lines must close,<br>go around every dot and survive a quarter turn.",
        hero(138, "607", "25", against=True),
        "Valid and different kolams in 1,000 drawings: VAE, then GAN",
        "Valid means that a drawing follows every rule without a mistake",
        dumbbells(
            rows,
            ("GAN", "VAE"),
            row=42,
            low=0,
            high=100,
            ticks=(0, 50, 100),
            digits=1,
            alt="Share of drawings that follow each rule",
        ),
        "Share of drawings that follow each rule, in percent.",
        "The GAN draws cleaner lines, but its four sides often don’t match, and it repeats itself. The VAE wins by variety. "
        "Both learned from patterns that our own program draws. They have never seen a kolam made by a person, and they "
        "don’t replace the artists.",
        "03-kolam-kala/README.md, Results",
    )


def overview_05():
    rows = [
        ("Word counts (TF-IDF)", "", 0.808, 0.217),
        ("Word vectors", "", 0.742, 0.050),
        ("Small GRU", "", 0.817, 0.267),
        ("MuRIL", "", 0.933, 0.850),
    ]
    return overview(
        "05",
        "“kal subah 6 baje alarm laga do.” What does this person<br>want? The app picks one of 60 intents.",
        hero(120, "0.217", "0.850"),
        "Accuracy on Hinglish, from word counts to MuRIL",
        "120 requests that we wrote, each in both scripts",
        dumbbells(
            rows,
            ("Devanagari", "Hinglish"),
            row=42,
            label_w=290,
            low=-0.1,
            ticks=(0, 0.5, 1),
            digits=3,
            alt="Accuracy in Devanagari and in Latin letters",
        ),
        "The same requests in two scripts. Only the letters change.",
        "On Hindi in Devanagari, counting words is almost as good as the large model. Write the same request in Latin "
        "letters, and the counts fall apart. MuRIL had read both scripts before we trained it. We wrote the test ourselves; "
        "real messages will be messier.",
        "05-bhasha-bodh/README.md, Results",
    )


WER = [
    ("Whisper tiny", 1.885),
    ("Whisper base", 1.572),
    ("Whisper small", 0.806),
    ("Small + LoRA", 0.261),
]


def overview_07():
    return overview(
        "07",
        "Can a laptop teach a speech model better Hindi?<br>Speak, and the app writes it down in Devanagari.",
        hero(138, "0.81", "0.26"),
        "Word error rate of Whisper small, before and after LoRA",
        "418 test clips of read Hindi. Lower is better",
        bars(WER, row=42, strong=(3,), alt="Word error rate of four models", shown="{:.3f}"),
        "Word error rate. Above 1 there are more mistakes than words.",
        "The small models heard the Hindi but often wrote it in Latin letters. 6.7 hours of speech and 27 minutes of training "
        "fixed most of that. About one word in four is still wrong, often by a single sign. We have not tested everyday voice "
        "notes yet.",
        "07-awaaz/README.md, Results",
    )


# ---- 03 Kolam Kala ----


def concept_03():
    flow = (
        Flow(936, 226)
        .node("x", 0, 0, 170, 84, "Kolam", "pale")
        .node("enc", 230, 0, 190, 84, "<b>Encoder</b>")
        .node("z", 480, 0, 196, 84, "<b>32 numbers</b><br>a short code")
        .node("dec", 736, 0, 200, 84, "<b>Decoder</b><br>draws it again", "solid")
        .node("n", 0, 140, 170, 84, "Random<br>numbers", "pale")
        .node("gen", 230, 140, 190, 84, "<b>Generator</b><br>draws", "solid")
        .node("dis", 480, 140, 196, 84, "<b>Discriminator</b><br>real or fake?")
        .node("real", 736, 140, 200, 84, "Real kolams", "pale")
        .edge("x", "enc")
        .edge("enc", "z")
        .edge("z", "dec")
        .edge("n", "gen")
        .edge("gen", "dis")
        .edge("real", "dis", "lr")
    )
    kl = group(mi("KL"), mo("("), mi("q"), SPACE, mo("‖"), SPACE, mi("N"), mo(")"))
    d, g = mi("D"), mi("G")
    blocks = [
        title("Two ways to invent a picture", "A VAE learns a short code for every drawing and can draw from new codes. A GAN lets two networks compete."),
        figure("Figure 3.1", flow.svg("A VAE and a GAN"), "Top: the VAE copies a kolam through a narrow gap. Bottom: the GAN’s generator tries to fool the discriminator."),
        columns(
            equation("3.1", mi("L"), mo("="), mi("copy error"), mo("+"), kl, size=32),
            "<p><b>VAE loss.</b> Draw it again well, and keep the codes q close to a normal cloud N, so that random codes work too.</p>",
            "500px 1fr", rule=True, align="center",
        ),
        columns(
            equation("3.2", f"<munder><mi>min</mi>{g}</munder>", SPACE, f"<munder><mi>max</mi>{d}</munder>", SPACE, SPACE, mi("log"), SPACE, d, mo("("), mi("x"), mo(")"), mo("+"), mi("log"), mo("("), mn(1), mo("−"), d, mo("("), g, mo("("), mi("z"), mo(")"), mo(")"), mo(")"), size=31),
            "<p><b>GAN game.</b> D wants to tell real x from drawn G(z). G wants D to be wrong. Both terms are averages.</p>",
            "580px 1fr", rule=True, align="center",
        ),
        plain("Mode collapse", "The generator wins if it finds one drawing that always passes. Then it draws that one for ever. Every single picture looks fine, so you only notice when you count the different ones."),
        columns(
            note("In our project", "A square kolam has 21 free choices. The VAE was allowed 32 numbers and used exactly 21. Nobody told it."),
            note("Common mistake", "Judging a generator by its best pictures. Ask also: how many are different, and how many are new?"),
        ),
    ]  # fmt: skip
    return chapter("03", "concept", blocks, "03-kolam-kala/README.md, What we learned")


def project_03():
    flow = (
        Flow(936, 92)
        .node("gen", 0, 0, 204, 88, "<b>Our program</b><br>draws by rule")
        .node("train", 244, 0, 204, 88, "<b>Training</b><br>18,000 kolams")
        .node("check", 488, 0, 204, 88, "<b>Rule check</b><br>1,000 drawings")
        .node("app", 732, 0, 204, 88, "<b>Static page</b><br>both models", "solid")
        .edge("gen", "train")
        .edge("train", "check")
        .edge("check", "app")
    )
    blocks = [
        title("How Kolam Kala works", "Kolam is a floor art of Tamil Nadu, drawn fresh every morning with rice flour. We work with one kind: lines that wind around a grid of dots."),
        figure("Figure 3.2", flow.svg("Pipeline of Kolam Kala"), "We made the data ourselves, so we can check every drawing against its rules."),
        figure("Figure 3.3", kolam_rows(), "The first five of each, nothing picked. Top: our program. Middle: the VAE. Bottom: the GAN."),
        facts((
            ("Rule", "Between two dots, the lines either cross or turn back. So no line ever ends"),
            ("Size", "7 x 7 dots, 64 x 64 pixels, no two kolams the same"),
            ("Room", "About 350,000 kolams follow the rules; we train on 18,000"),
            ("Licence", "Data and models are ours (MIT)"),
        )),
        note("With respect for the art", "Our models know nothing of the skill, the occasion or the meaning. Please don’t pass their pictures off as hand-made work."),
        live_line("03"),
    ]  # fmt: skip
    return chapter("03", "project", blocks, "03-kolam-kala/README.md, Data")


def results_03():
    rows = [
        ("Valid: follows every rule", "100%", "<b>60.7%</b>", "14.0%"),
        ("Valid and different, of 1,000", "1,000", "<b>607</b>", "25"),
        ("... and not in the training set", "1,000", "<b>570</b>", "20"),
        ("Valid ones that are copies", "0%", "<b>6.1%</b>", "37.1%"),
        ("KID x 1000 (lower is better)", "0.0", "<b>4.6</b>", "188.1"),
    ]
    blocks = [
        title("Valid is not enough", size=50),
        table("Table 3.1", "1,000 drawings from each model.", ("", "Real test<br>kolams", "VAE", "GAN"), rows, numeric=(1, 2, 3)),
        columns(
            plain("How to read it", "6.1% copies sounds bad. But fresh random kolams are in the training set 8.1% of the time, just by chance. So the VAE does not copy. The GAN does: it has few ideas, and some are old."),
            plain("Limitations", "Each model was trained once. Another GAN run can come out quite differently. And our rules only check the geometry. Whether a kolam is beautiful, a person has to say."),
        ),
        columns(
            figure("Figure 3.4", bars([("A cut line", 0.2), ("A little blur", 76)], w=500, label_w=150, row=48, shown="{:g}", strong=(0,), alt="KID after two changes"), "KID after we changed real kolams. The cut breaks every rule, and KID hardly notices. The blur breaks none."),
            plain("How the two fail", "The VAE can’t always decide, and then draws half a crossing. The GAN always decides, so its lines are cleaner. But its four sides often don’t match, and it draws the same few kolams again and again."),
            "500px 1fr", rule=True,
        ),
        note("Quality, variety and novelty", "After four epochs, nearly every drawing of our GAN was valid, and they were all the same kolam. Only counting the different ones showed it. KID learned from photos and can miss what matters here."),
    ]  # fmt: skip
    return chapter("03", "results", blocks, "03-kolam-kala/README.md, Results and What we learned")


# ---- 05 Bhasha Bodh ----


def two_scripts():
    """The same request in two scripts, as a word counter and as MuRIL see it."""
    body = ""
    rows = (("कल", "सुबह", "अलार्म", "लगा", "दो"), ("kal", "subah", "alarm", "laga", "do"))
    for r, words in enumerate(rows):
        y = 10 + r * 118
        for i, word in enumerate(words):
            x = i * 192
            fill = "none" if r else "var(--c)"
            body += f'<rect x="{x}" y="{y}" width="164" height="54" fill="{fill}" stroke="var(--c)" stroke-width="2"/>'
            body += f'<text x="{x + 82}" y="{y + 36}" font-size="25" font-weight="600" text-anchor="middle" fill="{"var(--navy)" if r else "#FFFFFF"}">{word}</text>'
            if not r:
                body += arrow([(x + 82, y + 60), (x + 82, y + 112)], "var(--navy)", 2, 10, "5 5")
    return svg(936, 190, body, label="One request in Devanagari and in Latin letters")


def concept_05():
    d, w = mi("d"), mi("w")
    blocks = [
        title("From counting words to reading them", "A model needs numbers. The question is what the numbers know: that a word is there, or what it means here.", 50),
        figure("Figure 5.1", two_scripts(), "“Set an alarm tomorrow morning.” For a word counter, no word below equals the word above it. For MuRIL, the two are neighbours."),
        columns(
            equation("5.1", mi("tf-idf"), mo("="), sub(mi("tf"), group(w, mo(","), d)), mo("·"), mi("log"), frac(mi("N"), sub(mi("df"), w))),
            "<p><b>TF-IDF.</b> A word counts more if it is in this sentence often and in few of the N sentences. This is the basic form.</p>",
            "460px 1fr", rule=True, align="center",
        ),
        columns(
            equation("5.2", mi("cos"), mo("("), mi("a"), mo(","), mi("b"), mo(")"), mo("="), frac(group(mi("a"), mo("·"), mi("b")), group(NORM.format("a"), SPACE, NORM.format("b")))),
            "<p><b>Cosine similarity.</b> Embeddings give every word or sentence a direction. Close directions, close meaning.</p>",
            "460px 1fr", rule=True, align="center",
        ),
        columns(
            plain("word2vec: one point per word", "It found weekdays and cities by itself. But “दो” is a number and also makes a request polite, and it gets only one place."),
            plain("BERT: a point in each sentence", "MuRIL is a BERT for 17 languages. It gives “दो” another vector in every sentence, because the neighbours count."),
            rule=True,
        ),
        note("In our project", "We never taught MuRIL Hinglish. But before our training, 97% of our Hinglish sentences already lay closest to their own Devanagari twin. What it learns about “मौसम”, it also learns about “mausam”."),
    ]  # fmt: skip
    return chapter("05", "concept", blocks, "05-bhasha-bodh/README.md, What we learned")


def project_05():
    flow = (
        Flow(936, 270)
        .node("raw", 0, 0, 280, 92, "<b>MASSIVE, Hindi</b><br>16,521 requests")
        .node("base", 328, 0, 280, 92, "<b>Three baselines</b><br>TF-IDF, word2vec, GRU")
        .node("muril", 656, 0, 280, 92, "<b>MuRIL</b><br>fine-tuned")
        .node("ours", 0, 170, 280, 92, "<b>Our Hinglish test</b><br>120 requests, two scripts")
        .node("eval", 328, 170, 280, 92, "<b>Shared test</b><br>same spelling rules")
        .node("app", 656, 170, 280, 92, "<b>Static page</b><br>GRU first, MuRIL on click", "solid")
        .edge("raw", "base")
        .edge("base", "eval", "bt")
        .edge("raw", "muril", "tt", via=((140, -26), (796, -26)))
        .edge("muril", "eval", "bt", shift=(0, 60), via=((796, 131), (528, 131)))
        .edge("ours", "eval")
        .edge("eval", "app")
    )
    figure_ = flow.svg("Pipeline of Bhasha Bodh").replace(
        'viewBox="0 0 936 270"', 'viewBox="0 -34 936 304"'
    )
    blocks = [
        title("How Bhasha Bodh works", "People type to assistants in Hindi, in Latin letters, or in a mix. The app says what they want: an alarm, a song, the weather."),
        figure("Figure 5.2", figure_, "Nobody trained on our Hinglish test, or chose anything with it."),
        facts((
            ("Data", "MASSIVE by FitzGerald and others at Amazon: requests to a voice assistant"),
            ("Split", "11,514 for training, 2,033 for our choices, 2,974 for the test"),
            ("Uneven", "The largest of the 60 intents has 810 training sentences, the smallest 4"),
            ("Licence", "MASSIVE CC BY 4.0; MuRIL Apache-2.0; our own sentences MIT"),
        )),
        plain("Two models on one page", "The GRU is a 1 MB download and answers at once. MuRIL is better everywhere, but it is 143 MB. Nobody should download that without being asked, so it waits behind a button that shows its size."),
        note("What we noticed in the data", "Some labels are wrong: a request to switch the lights off is labelled “lights on”. That intent has only 22 examples, so each mistake hurts."),
        live_line("05"),
    ]  # fmt: skip
    return chapter("05", "project", blocks, "05-bhasha-bodh/README.md and MODEL_CARD_MURIL.md")


def results_05():
    rows = [
        ("TF-IDF + logistic regression", "0.834", "0.787", "0.217", "31.8 MB"),
        ("word2vec + logistic regression", "0.753", "0.685", "0.050", "1.3 MB"),
        ("bi-GRU", "0.821", "0.784", "0.267", "2.0 MB"),
        ("MuRIL", "0.870", "0.839", "0.850", "950 MB"),
    ]
    rare = [("TF-IDF", 0.543), ("word2vec", 0.369), ("bi-GRU", 0.567), ("MuRIL", 0.668)]
    blocks = [
        title("Counting works, until the script changes", size=48),
        table("Table 5.1", "2,974 Hindi test sentences, and our 120 in Hinglish.", ("Model", "Hindi<br>accuracy", "Hindi<br>macro-F1", "Hinglish<br>accuracy", "Size"), rows, best=(3,), numeric=(1, 2, 3, 4)),
        columns(
            plain("How to read it", "In short requests, one word often gives everything away. So counting is strong, and the GRU doesn’t beat it. MuRIL’s lead on Hindi is small. Its lead on Hinglish is huge."),
            plain("Limitations", "We wrote the Hinglish test ourselves, and it is small. 4% of the Hindi test sentences are also in the training set, word for word. The model has no answer for “none of these”."),
        ),
        columns(
            figure("Figure 5.3", bars(rare, w=480, label_w=120, row=40, strong=(3,), shown="{:.3f}", vmax=0.8, alt="F1 on the ten rarest intents"), "F1 on the 10 rarest intents of the Hindi test. Few examples hurt every model."),
            plain("Why MuRIL reads Hinglish", "We taught it nothing about Hinglish. But even before our training, 97% of our Hinglish sentences lay closest to their own Devanagari twin. So what it learns about “मौसम” it also learns about “mausam”."),
            "480px 1fr", rule=True,
        ),
        note("Start simple, then test what people type", "TF-IDF nearly matched MuRIL on Hindi, and shows how hard the task is. Only the Hinglish test showed why the large model is needed."),
    ]  # fmt: skip
    return chapter("05", "results", blocks, "05-bhasha-bodh/README.md, Results and Data")


# ---- 07 Awaaz ----


def concept_07():
    flow = (
        Flow(936, 226)
        .node("wave", 0, 0, 190, 88, "<b>Sound</b><br>as a map of tones", "pale")
        .node("enc", 249, 0, 190, 88, "<b>Encoder</b><br>listens")
        .node("dec", 498, 0, 190, 88, "<b>Decoder</b><br>writes")
        .node("text", 747, 0, 189, 88, "<b>Text</b><br>piece by piece", "pale")
        .node(
            "lora",
            249,
            140,
            439,
            84,
            "<b>LoRA</b>: small extra matrices in every attention layer",
            "solid",
        )
        .edge("wave", "enc")
        .edge("enc", "dec")
        .edge("dec", "text")
        .edge("lora", "enc", "tb", shift=(-124, 0))
        .edge("lora", "dec", "tb", shift=(125, 0))
    )
    w, r = mi("W"), mi("r")
    blocks = [
        title("Small additions to a large model", "Whisper has an encoder that listens and a decoder that writes. LoRA leaves both as they are and trains only small additions.", 50),
        figure("Figure 7.1", flow.svg("Whisper with LoRA"), "The dark box is all we trained: 1.4% of the numbers."),
        columns(
            equation("7.1", sup(w, mo("′")), mo("="), w, mo("+"), frac(mi("α"), r), SPACE, mi("B"), mi("A")),
            "<p><b>LoRA.</b> W stays frozen. A and B are thin matrices with a small rank r, so B times A is as large as W but has few numbers to learn. α sets how much it counts.</p>",
            "400px 1fr", rule=True, align="center",
        ),
        columns(
            equation("7.2", mi("WER"), mo("="), frac(group(mi("S"), mo("+"), mi("D"), mo("+"), mi("I")), mi("N"))),
            "<p><b>Word error rate.</b> Wrong (S), missing (D) and extra words (I), divided by the N words that were said. It can be above 1.</p>",
            "400px 1fr", rule=True, align="center",
        ),
        plain("Check the ruler first", "Whisper’s own normaliser removes the vowel signs of Hindi. Then मेरी किताब (my book) and मेरा कातिब (my scribe) look the same, and a real mistake disappears. We wrote our own, which keeps every sign. So our numbers can’t be compared with papers that use Whisper’s."),
        columns(
            note("In our project", "Rank 32 and α 64. It needed 2.2 GB of GPU memory, so our laptop was enough."),
            note("Common mistake", "Training too long. In the fourth pass the training loss still fell, but the dev WER rose."),
        ),
    ]  # fmt: skip
    return chapter("07", "concept", blocks, "07-awaaz/README.md and MODEL_CARD_LORA.md")


def project_07():
    flow = (
        Flow(936, 270)
        .node("raw", 0, 0, 280, 92, "<b>FLEURS, Hindi</b><br>6.7 hours to train on")
        .node("lora", 328, 0, 280, 92, "<b>Whisper small</b><br>LoRA, 27 minutes")
        .node("eval", 656, 0, 280, 92, "<b>Shared test</b><br>418 clips")
        .node("merge", 656, 170, 280, 92, "<b>Merge and publish</b><br>484 MB on the Hub")
        .node("action", 328, 170, 280, 92, "<b>GitHub Actions</b><br>uploads the app")
        .node("app", 0, 170, 280, 92, "<b>ZeroGPU Space</b><br>speak or upload", "solid")
        .edge("raw", "lora")
        .edge("lora", "eval")
        .edge("eval", "merge", "bt")
        .edge("merge", "action", "lr")
        .edge("action", "app", "lr")
    )
    blocks = [
        title("How Awaaz works", "Many people would rather speak than type Hindi. The app turns a recording into Hindi text."),
        figure("Figure 7.2", flow.svg("Pipeline of Awaaz"), "Trained on a laptop, published on the Hub, and deployed by a merge."),
        facts((
            ("Data", "FLEURS from Google: people read sentences aloud"),
            ("Split", "2,115 clips for training, 239 for our choices, 418 for the test"),
            ("Model", "Whisper small, 242 million weights; 3.5 million more were trained"),
            ("Licence", "FLEURS CC BY 4.0; Whisper Apache-2.0"),
        )),
        plain("Why the word error rate was above 1", "The smallest Whisper heard Hindi and wrote it in Latin letters. For the score, every such word is wrong. Read the output before you trust a number: “useless” was really “the wrong alphabet”."),
        note("Privacy is in the defaults", "Gradio keeps every run in the visitor’s browser and offers to share a recording in public. We switched both off. Temporary files are deleted within a few minutes."),
        live_line("07"),
    ]  # fmt: skip
    return chapter("07", "project", blocks, "07-awaaz/README.md, Data and Results")


def results_07():
    rows = [
        ("Whisper tiny", "38 million", "1.885", "1.672"),
        ("Whisper base", "73 million", "1.572", "1.409"),
        ("Whisper small", "242 million", "0.806", "0.471"),
        ("Whisper small + LoRA", "the same", "0.261", "0.092"),
    ]
    kinds = [
        ("Names", "", 19, 37),
        ("English words", "", 16, 40),
        ("Numbers", "", 12, 53),
        ("All other words", "", 48, 78),
    ]
    blocks = [
        title("27 minutes of training, three times better", size=46),
        table("Table 7.1", "418 test clips, 10,315 words. WER counts words, CER characters.", ("Model", "Weights", "WER", "CER"), rows, best=(3,), numeric=(1, 2, 3)),
        columns(
            plain("How to read it", "CER is much lower than WER: many words are wrong by one sign only, such as हैं written as है. Some of these “mistakes” are even right, because two spellings are correct."),
            plain("Limitations", "Only 6 clips have no mistake at all. Noise hurts: WER goes from 0.23 to 0.55 when it is as loud as the voice. It can invent a sentence. Our own voice notes are not recorded yet."),
        ),
        columns(
            figure("Figure 7.3", dumbbells(kinds, ("Before", "After LoRA"), 520, 190, 42, 0, 100, (0, 50, 100), 0, alt="Words written exactly right, before and after LoRA"), "Words written exactly right, in percent."),
            plain("A little of the right data", "Whisper has heard 680,000 hours of speech, but only 12 of them were Hindi written down as Hindi. We added 6.7 hours and 1.4% extra weights."),
            "520px 1fr", rule=True,
        ),
        note("Why LoRA", "We trained 1.4% of the numbers on a 4 GB laptop GPU, and the adapter is 14 MB instead of 484. Nothing is lost: take the adapter off, and the original model is back."),
    ]  # fmt: skip
    return chapter("07", "results", blocks, "07-awaaz/README.md, Results")


PAGES = {
    "A03": overview_03,
    "A05": overview_05,
    "A07": overview_07,
    "03-concept": concept_03,
    "03-project": project_03,
    "03-results": results_03,
    "05-concept": concept_05,
    "05-project": project_05,
    "05-results": results_05,
    "07-concept": concept_07,
    "07-project": project_07,
    "07-results": results_07,
}
