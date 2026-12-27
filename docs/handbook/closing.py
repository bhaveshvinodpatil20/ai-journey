"""The last pages: engineering, revision and sources."""

from components import Flow, columns, figure, files, note, number, page, plain, table, title
from kit import PROJECTS

DEPLOY = "docs/deploy-options.md"


def engineering_1():
    rows = [
        ("The model runs", "in the visitor’s browser", "on a GPU at Hugging Face"),
        ("Good for", "small models", "Whisper, a language model"),
        ("Daily limit", "none", "2 minutes of GPU without a login"),
        ("Your photo or voice", "stays on the phone", "goes to a server"),
        ("Our projects", "01 to 05 and 08", "06, 07 and 09"),
    ]
    rows = [(f"<b>{a}</b>", b, c) for a, b, c in rows]
    blocks = [
        title("Where a demo lives", "All our demos are free to use and free to host. That decided more of the design than we expected."),
        table("Table 10.1", "The two kinds of Hugging Face Spaces that we use.", ("", "Static page", "Gradio on ZeroGPU"), rows),
        plain("One home for the models", "Models and their cards live in one organisation on the Hugging Face Hub. Each release gets a version tag, and every demo loads a fixed version. So a new upload can’t break a running demo, and going back is easy."),
        columns(
            plain("The limits we ran into", "A free account may host only two Spaces on ZeroGPU. So 07 runs on Bhavesh’s account, and 06 and 09 on Raj’s. A visitor’s GPU minutes are counted per day, so we keep every call short."),
            plain("“No CUDA GPUs are available”", "In 06, a small search model ran on the CPU next to the language model on the GPU, and every call failed. We found it with tiny test apps, one change at a time. The fix: all models on the GPU, in one call."),
            rule=True,
        ),
        note("Interview angle", "<b>“How do you deploy a model?”</b> Ask first how large it is and who pays. A small model in the browser never sleeps, costs nothing and keeps the photo private. A large one needs a GPU, a queue and a plan for the day when there is no GPU."),
    ]  # fmt: skip
    return page(
        "engineering-1", "nav", "Chapter 10: Engineering", "The Hub and Spaces", blocks, DEPLOY
    )


def engineering_2():
    flow = (
        Flow(936, 214)
        .node("pr", 0, 61, 190, 92, "<b>Pull request</b>")
        .node("lint", 249, 0, 230, 62, "<b>Lint and format</b>")
        .node("tests", 249, 76, 230, 62, "<b>Changed projects</b>")
        .node("apps", 249, 152, 230, 62, "<b>Every app imports</b>")
        .node("merge", 538, 61, 170, 92, "<b>Review<br>and merge</b>")
        .node("space", 766, 61, 170, 92, "<b>07 uploads<br>itself</b>", "solid")
        .edge("pr", "lint", via=((219, 107), (219, 31)))
        .edge("pr", "tests")
        .edge("pr", "apps", via=((219, 107), (219, 183)))
        .edge("lint", "merge", shift=(0, -20), via=((508, 31), (508, 87)))
        .edge("tests", "merge")
        .edge("apps", "merge", shift=(0, 20), via=((508, 183), (508, 127)))
        .edge("merge", "space")
    )
    rows = [
        ("01", "Devanagari letters", "CC BY 4.0", "MIT"),
        ("02", "PlantVillage photos", "CC BY-SA 3.0", "CC BY-SA 3.0"),
        ("03", "Our own kolams", "MIT", "MIT"),
        ("04", "RDD2022 road photos", "CC BY-SA 4.0", "CC BY-SA 4.0"),
        ("05", "MASSIVE requests", "CC BY 4.0", "GRU MIT, MuRIL Apache-2.0"),
        ("06", "The Constitution", "Copyright Act, 1957", "index CC BY 4.0"),
        ("07", "FLEURS speech", "CC BY 4.0", "Apache-2.0"),
        ("08", "None, simulated", "not needed", "MIT"),
    ]
    # Each row is checked against the README and the main model card of its project.
    cards = {
        "04": "MODEL_CARD_RTDETR.md",
        "05": "MODEL_CARD_MURIL.md",
        "07": "MODEL_CARD_LORA.md",
        "03": "MODEL_CARD_VAE.md",
    }
    rows = [
        (
            f'<b data-n="label" data-file="{PROJECTS[m][5]}/README.md {cards.get(m, "MODEL_CARD.md")}">{m}</b>',
            *rest,
        )
        for m, *rest in rows
    ]
    blocks = [
        title("Checks before anyone sees it", size=50),
        figure("Figure 10.1", flow.svg("Checks on a pull request"), "GitHub Actions. The safety cases of the capstone run every time too, with fakes for the models."),
        plain("Deploy without passing a token around", "A merge that changes the Awaaz app starts a workflow, and that uploads the folder to its Space. The token is a GitHub secret. Only the upload step can see it, and pull requests from forks never get it."),
        '<div class="tight">' + table("Table 10.2", "What the data allows, and the licence of what we publish.", ("", "Data", "Licence of the data", "Our models"), rows) + "</div>",
        columns(
            note("Share-alike", "Photos under a share-alike licence pass it on, as we read it. So 02 and 04 are not MIT."),
            note("Still missing", "A licence scan in CI. Our check is a script for one app. The incident in chapter 9 showed why that is not enough."),
        ),
    ]  # fmt: skip
    return page(
        "engineering-2",
        "nav",
        "Chapter 10: Engineering",
        "CI, deployment and licences",
        blocks,
        files(
            "docs/deploy-options.md, ci.yml, each README and model card",
            DEPLOY,
            ".github/workflows/ci.yml",
        ),
    )


QUESTIONS = [
    ("What does backpropagation do?", "It uses the chain rule to find out how much each weight adds to the error, from the last layer back to the first. Gradient descent then changes the weights. We wrote it once in NumPy for Akshar and checked it against small nudges."),
    ("Why do you need a non-linear function such as ReLU?", "Without it, many layers collapse into one weighted sum, however deep the network is. ReLU keeps positive values and sets the rest to zero. It is cheap, and its slope doesn’t fade for positive values."),
    ("Why is a CNN better than a fully connected network for images?", "It shares small filters over all positions. So it needs fewer weights and copes with small shifts. On Devanagari letters our CNN made 72 mistakes, the fully connected network 663, with about half the weights."),
    ("How do you see overfitting, and what do you do?", "The training loss keeps falling while the validation loss rises. Stop early, add data or augmentation, use dropout or weight decay, or take a smaller model. In Awaaz, the fourth pass made the dev score worse, so we kept the third."),
    ("What is transfer learning, and when does it fail?", "Start from a model trained on a large set, and train its last layers on yours. It saves data and time. It doesn’t save you from a bad dataset: Fasal Doctor fell from 98.6% in the lab to 28.8% in the field."),
    ("What is the difference between a VAE and a GAN?", "A VAE learns to compress and redraw, and samples from its code. It is stable but a little blurry. A GAN learns by competition. It is sharp, but may repeat itself. We got 607 valid and different kolams from the VAE and 25 from the GAN."),
    ("What do IoU and mAP measure?", "IoU is the overlap of two boxes, divided by their joint area. mAP averages, over all classes, how well the detector ranks right boxes above wrong ones. mAP@0.5 counts a box as right from an IoU of 0.5."),
    ("How does attention work?", "Every token sends a query and compares it with the keys of all tokens. Softmax turns the matches into weights, and the token takes that mix of values. So “band” can look at “light” and know what to turn off."),
    ("BERT or GPT: what is the difference?", "BERT is an encoder. It reads in both directions and is good for labels and embeddings. GPT is a decoder. It sees only what came before, and writes the next token. We used MuRIL, a BERT, for intents, and Qwen, a decoder, for answers."),
    ("What is RAG, and why use it?", "Retrieval-augmented generation: search first, then let the model answer from what was found, with the source. You can update the texts without training. The search is the weak point: with a right Article in front of it, our model cited one in 44 of 48 answers."),
    ("How do you evaluate a RAG system?", "Test the parts apart. Search: Recall@k and MRR. Answer: is the citation right, and does the text support every sentence? Refusals: does it say no when it should? A right citation is not yet a right answer, so people have to read some."),
    ("What is LoRA?", "It freezes the model and adds two thin matrices to some layers. Only those are trained. For Awaaz that was 1.4% of the weights, on a laptop GPU, and the word error rate fell from 0.806 to 0.261."),
    ("How do you reduce hallucinations?", "Give the model the source, ask for a citation, check it in code, and allow it to refuse. Use fixed texts where a mistake is dangerous. You can lower the risk but not remove it: Kisan Mitra still answered 3 questions from a wrong section."),
    ("What is the difference between Q-learning and DQN?", "Q-learning keeps a table with one value for every state and action. DQN replaces the table by a network, which can guess for states it has never seen. A replay buffer and a slow target network keep the training stable."),
    ("Your model is good in the notebook and bad in real life. Why?", "Real data is different from the test data. Look for shortcuts, copies in both splits and missing cases. Test on data from the place of use. Then look at the system: our bot failed because one program wasn’t reachable, not because of a model."),
]  # fmt: skip


def questions(key, first, heading, lead, source, extra=()):
    rows = [
        f'<div class="qa"><span class="k" data-n="label">{i}</span><p><b>{q}</b><br>{a}</p></div>'
        for i, (q, a) in enumerate(QUESTIONS, 1)
        if first <= i < first + 5
    ]
    blocks = [title(heading, lead, 50), *rows, *extra]
    return page(key, "nav", "Revision", f"Questions {first} to {first + 4}", blocks, source)


def revision_1():
    tip = note("How to use an answer", "Give the short answer first. Then add one sentence from a project you know well, with its number and its limit.")  # fmt: skip
    return questions("revision-1", 1, "Top 15 interview questions", "Deep learning first, then generative AI. Cover the answer and try it yourself.", files("README.md of 01-akshar, 02-fasal-doctor and 07-awaaz", "01-akshar/README.md", "02-fasal-doctor/README.md", "07-awaaz/README.md"), (tip,))  # fmt: skip


def revision_2():
    return questions("revision-2", 6, "Generation, boxes and attention", "Questions 6 to 10 lead from pictures to language.".replace("6 to 10", '<span data-n="label">6 to 10</span>'), files("README.md of 03-kolam-kala, 05-bhasha-bodh, 06-samvidhan-saathi", "03-kolam-kala/README.md", "05-bhasha-bodh/README.md", "06-samvidhan-saathi/README.md"))  # fmt: skip


def revision_3():
    tip = note(
        "The answer that always helps",
        "Say what your model can’t do. An interviewer will ask anyway, and it shows that you looked.",
    )
    return questions("revision-3", 11, "Generative AI and real life", "The last five are the ones where a story from your own project counts most.", files("README.md of 07 to 09, and KNOWN_ISSUES.md of 09-kisan-mitra", "07-awaaz/README.md", "08-dabbawala-dqn/README.md", "09-kisan-mitra/README.md", "09-kisan-mitra/docs/KNOWN_ISSUES.md"), (tip,))  # fmt: skip


SOURCES = [  # pages, number, file, where in the file
    (("A01", "01-results"), "95.20% → 99.48%", "01-akshar/README.md", "Results"),
    (("A02", "02-results"), "98.6% → 28.8%", "02-fasal-doctor/README.md", "Results"),
    (("A03", "03-results"), "607 and 25", "03-kolam-kala/README.md", "Results"),
    (("A04", "04-results"), "0.208 and 0.179", "04-sadak-suraksha/README.md", "Results, India"),
    (("A05", "05-results"), "0.217 → 0.850", "05-bhasha-bodh/README.md", "Results, Hinglish"),
    (
        ("A06", "06-results"),
        "0.00 → 0.73",
        "06-samvidhan-saathi/README.md",
        "Results, search in Hindi",
    ),
    (("A07", "07-results"), "0.806 → 0.261", "07-awaaz/README.md", "Results, word error rate"),
    (
        ("A08", "08-results"),
        "24 to 31 ms, 0.6 ms",
        "08-dabbawala-dqn/README.md",
        "Results, time per decision",
    ),
    (("A09", "09-results"), "10 of 10", "09-kisan-mitra/README.md", "Results, criterion 5"),
    (("A09", "09-results"), "0.875 and 0.312", "09-kisan-mitra/README.md", "Results, criterion 4"),
    (
        ("09-incident",),
        "46 of 65 sections",
        "docs/incidents/2026-12-26-restricted-text.md",
        "Summary",
    ),
]


def sources():
    rows = [
        (
            f'<span data-n="label">{", ".join(str(number(k)) for k in keys)}</span>',
            f"<b>{n}</b>",
            f'<span data-n="label" data-file="{path}">{path}<br><span class="by">{place}</span></span>',
        )
        for keys, n, path, place in SOURCES
    ]
    blocks = [
        title(
            "Sources and numbers",
            "Where every headline number comes from. All files are in our repo.",
        ),
        f'<div class="where">{table("Table S1", "Headline numbers and key claims.", ("Pages", "Number", "File and place"), rows)}</div>',
        note(
            "And all the other numbers?",
            "The footer of each page names its files. The build looks up every number in them, and fails if one is missing. "
            "Made-up examples are labelled. The full list is in <b>docs/handbook/number_sources.csv</b>.",
        ),
    ]
    return page("sources", "nav", "Appendix", "Sources", blocks, "the files in the table")


PAGES = {
    "engineering-1": engineering_1,
    "engineering-2": engineering_2,
    "revision-1": revision_1,
    "revision-2": revision_2,
    "revision-3": revision_3,
    "sources": sources,
}
