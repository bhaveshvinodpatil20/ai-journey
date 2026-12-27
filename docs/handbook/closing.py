"""The last pages: engineering and sources."""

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
        note("Browser or GPU", "A small model in the browser never sleeps, costs nothing and keeps the photo private. A large one needs a GPU, a queue and a plan for the day when there is no GPU."),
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
    "sources": sources,
}
