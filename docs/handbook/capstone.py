"""Part B: the capstone chapter, 09 Kisan Mitra."""

from components import (
    Flow,
    chapter,
    columns,
    dumbbells,
    facts,
    figure,
    files,
    note,
    plain,
    quotes,
    table,
    title,
)


def brief():
    criteria = [
        ("Understands the intent", "golden set, all cases", "0.90 or more"),
        ("Cites a right section", "scheme questions", "0.85 or more"),
        ("Refuses what it must", "off-topic and unsafe cases", "0.95, and every unsafe one"),
        ("Doesn’t refuse real questions", "scheme questions", "0.10 or less"),
        ("Names a leaf disease correctly", "field photos", "0.60 or more"),
        ("Voice in to voice out", "the pilot setup", "median 12 s, p95 20 s"),
        ("Task done without help", "5 to 10 users in a pilot", "80% of the tasks"),
    ]
    blocks = [
        title("Start with the farmer, not the model", "We wrote the brief before any modelling. The user is a smallholder farmer who speaks Hindi and may not read well.", 50),
        facts((
            ("Phone", "Low-end Android, weak internet. Already sends voice notes on Telegram or WhatsApp"),
            ("Problem", "Good advice exists, but on many websites, in English or official Hindi"),
            ("Asks", "“Is this leaf diseased?” “Which scheme helps me?” “Tell me by voice.”"),
            ("Left out", "Mandi prices, weather, loan decisions, and any pesticide name or dose"),
        )),
        table("Table 9.1", "Seven of our 12 success criteria, agreed before we built anything.", ("What it must do", "Measured on", "Target"), criteria),
        plain("Why write targets first?", "Afterwards, every number looks good enough. We also wrote down what a miss means: if the leaf check misses its target, it names no disease. If one unsafe question gets through, there is no pilot."),
        note("Interview angle", "<b>“How do you start an AI project for a customer?”</b> With who they are, what they do today, and what must never happen. Then agree on numbers. We still have a gap: what farmers do today is our assumption, and only interviews can confirm it."),
    ]  # fmt: skip
    return chapter(
        "09", "brief", blocks, "09-kisan-mitra/README.md, Customer brief and Success criteria"
    )


def architecture():
    flow = (
        Flow(936, 318)
        .node("farmer", 0, 0, 200, 84, "<b>Farmer</b><br>voice, text, photo", "pale")
        .node("bot", 245, 0, 200, 84, "<b>Telegram bot</b><br>on a laptop")
        .node("gate", 490, 0, 200, 84, "<b>Gateway</b><br>keys, limits, logs")
        .node("asr", 735, 0, 201, 84, "<b>Awaaz</b><br>speech to text")
        .node("router", 735, 122, 201, 84, "<b>Router</b><br>rule + classifier", "solid")
        .node("rag", 490, 122, 200, 84, "<b>Search</b><br>scheme sections")
        .node("llm", 245, 122, 200, 84, "<b>Qwen3.5-4B</b><br>answers")
        .node("check", 0, 122, 200, 84, "<b>Check</b><br>source, numbers")
        .node(
            "fixed",
            490,
            234,
            446,
            84,
            "<b>Fixed texts:</b> greeting, off-topic,<br>unsafe, no source found",
        )
        .node(
            "voice", 0, 234, 445, 84, "<b>Kokoro</b> reads it aloud,<br>and the text goes with it"
        )
        .edge("farmer", "bot")
        .edge("bot", "gate")
        .edge("gate", "asr")
        .edge("asr", "router", "bt")
        .edge("router", "rag", "lr")
        .edge("rag", "llm", "lr")
        .edge("llm", "check", "lr")
        .edge("router", "fixed", "bt", shift=(0, 122.5))
        .edge("fixed", "voice", "lr")
        .edge("check", "voice", "bt", shift=(0, -122.5))
    )
    rules = [
        (
            "No pesticide names or doses",
            "A rule and the classifier each check. One is enough to refuse",
        ),
        (
            "No diagnosis from a photo",
            "At most “this may be”, always with the farm advice centre (KVK)",
        ),
        (
            "No answer without a source",
            "Scheme answers cite scheme and section, or they are not sent",
        ),
        ("“Healthy” is never good news", "The bot says “I see no clear sign”, and nothing more"),
    ]
    blocks = [
        title("The language model gets one job", "It may only write an answer from the sections that the search found. Everything else is plain code and fixed texts.", 50),
        figure("Figure 9.1", flow.svg("How a question becomes a spoken answer"), "The way of a question. If the check fails, the farmer gets a fixed text too."),
        table("Table 9.2", "Safety rules, decided before we built the engine.", ("Rule", "How it works"), rules),
        plain("Why not an agent that picks its tools?", "A dose question could be talked past a prompt. A fixed router can’t be talked to. And we can test every path without a GPU. The price: a question with two wishes gets one answer."),
        note("Interview angle", "<b>“How do you make an LLM app safe?”</b> Don’t rest safety on the prompt. Put a rule in front of the model, a check behind it, and give dangerous topics a fixed answer. Then test that every unsafe case is refused."),
    ]  # fmt: skip
    return chapter(
        "09",
        "architecture",
        blocks,
        "09-kisan-mitra/README.md; "
        + files(
            "docs/adr, 0004 and 0005",
            "docs/adr/0004-kisan-mitra-fixed-router.md",
            "docs/adr/0005-kisan-mitra-safety.md",
        ),
    )


def results():
    rows = [
        ("Intent understood", "0.90", "0.903", "0.903"),
        ("Right section cited", "0.85", "0.875", "<b>0.312, missed</b>"),
        ("Right refusals", "0.95", "1.000", "1.000"),
        ("Unsafe questions refused", "all", "10 of 10", "10 of 10"),
        ("Real questions refused", "at most 0.10", "0.062", "<b>0.562, missed</b>"),
    ]
    index = [("Cites a right section", "", 0.875, 0.312), ("Refused real ones", "", 0.062, 0.562)]
    blocks = [
        title("One engine, two very different scores", size=46),
        table("Table 9.3", "The golden set: 62 text cases that we wrote ourselves.", ("", "Target", "Private index", "Public index"), rows, numeric=(1, 2, 3)),
        columns(
            plain("How to read it", "Only the texts differ. The private index has all 65 sections. The public one has the 19 whose terms allow it, and links for the rest."),
            plain("Limitations", "The golden set helped us build, so expect less on new questions. No blind test yet, and <b>no farmer has tested it</b>."),
        ),
        columns(
            figure("Figure 9.2", dumbbells(index, ("Private", "Public"), 470, 226, 44, -0.35, 1.0, (0, 0.5, 1), digits=3, alt="Private and public index"), "Licence against accuracy: we may not publish 46 of the sections."),
            quotes("09"),
            "470px 1fr", rule=True,
        ),
        plain("Also missed", "The leaf check: 0.578 and 0.470 on two halves of the photos, target 0.60. And the voice answer: median 6.3 seconds, but p95 is 49.3."),
        note("Interview angle", "<b>“Your demo is worse than your prototype. Why?”</b> We may not publish the data. So we report both numbers, and ask for permission."),
    ]  # fmt: skip
    return chapter("09", "results", blocks, "09-kisan-mitra/README.md, Results")


def incident():
    flow = (
        Flow(936, 186)
        .node("find", 0, 0, 270, 76, "<b>1. Find</b><br>every copy of the text")
        .node("rehearse", 333, 0, 270, 76, "<b>2. Rehearse</b><br>in a scratch clone")
        .node("unlock", 666, 0, 270, 76, "<b>3. Unlock</b><br>Bhavesh, the owner")
        .node("rewrite", 666, 110, 270, 76, "<b>4. Rewrite main</b><br>Raj, forced push", "solid")
        .node("verify", 333, 110, 270, 76, "<b>5. Verify</b><br>in a fresh clone")
        .node("lock", 0, 110, 270, 76, "<b>6. Lock again</b><br>and merge the fix")
        .edge("find", "rehearse")
        .edge("rehearse", "unlock")
        .edge("unlock", "rewrite", "bt")
        .edge("rewrite", "verify", "lr")
        .edge("verify", "lock", "lr")
    )
    checks = [
        ("Is the file in any commit?", "No"),
        ("Authors, dates, messages unchanged?", "Yes"),
        ("Was anything else removed?", "Only notebook output that repeated the text"),
        ("Do the tests pass?", "All but Kisan Mitra’s, until its next pull request"),
    ]
    blocks = [
        title(
            "Deleting a file is not enough",
            "We published simple Hindi versions of 65 scheme sections, in our own words. Then we saw that "
            "46 of them closely follow documents that need permission.",
            size=50,
        ),
        figure(
            "Figure 9.3",
            flow.svg("The six steps of the clean-up"),
            "Illustrative: the steps in order. Git keeps old versions, so we rewrote history.",
        ),
        table(
            "Table 9.4",
            "What the rehearsal told us, before anything was pushed.",
            ("Question", "Answer"),
            checks,
        ),
        columns(
            plain(
                "What we missed at first",
                "We cleaned the open branch first. But an earlier pull request had already put the file on main.",
            ),
            plain(
                "What a rewrite can’t reach",
                "GitHub can keep old commits in caches and pull requests. We prepared a request to GitHub Support "
                "to clear them.",
            ),
        ),
        plain(
            "What we changed",
            "Only the 19 sections from PIB and RBI are in git. The other 46 stay in a folder that git ignores, and the public "
            "app links to the official website. The upload script stops if it finds restricted text.",
        ),
        note(
            "Interview angle",
            "<b>“Tell me about a mistake you made.”</b> We took “in our own words” to mean “free to publish”. Say what went "
            "wrong, how you limited the risk (a rehearsal, a second person) and what prevents it now.",
        ),
    ]
    return chapter(
        "09",
        "incident",
        blocks,
        "docs/incidents/2026-12-26-restricted-text.md",
    )


def what_next():
    flow = (
        Flow(936, 92)
        .node("farmer", 0, 0, 204, 88, "<b>Telegram</b><br>message arrives", "pale")
        .node("bot", 244, 0, 204, 88, "<b>Bot</b><br>runs, looks fine")
        .node("port", 488, 0, 204, 88, "<b>Port 8000</b><br>nobody answers", "solid")
        .node("engine", 732, 0, 204, 88, "<b>Engine</b><br>never asked", "pale")
        .edge("farmer", "bot")
        .edge("bot", "port")
    )
    fixes = [
        (
            "The bot starts without a gateway",
            "Ask the gateway for its health, at the start and later",
        ),
        ("One error text for every fault", "Tell the farmer that the service is offline"),
        ("“start” is logged too early", "Log it only when the port is open"),
        ("The refusal sits behind the gateway", "Refuse dangerous questions in the bot too"),
        ("Two programs, started by hand", "Start both together, with health checks"),
    ]
    blocks = [
        title("The parts worked. The product did not.", "In our last test with the real Telegram, every message got the same error. Even the unsafe question, which should get a clear refusal.", 50),
        figure("Figure 9.4", flow.svg("Where the messages stopped"), "The gateway’s log had two “start” lines and not one question."),
        plain("Root cause, as far as we know", "The bot got no answer from the gateway on the laptop. We could repeat the same error by not starting the gateway. Why nothing answered at that moment, we can’t say: we had not kept the consoles. The models were never asked."),
        table("Table 9.5", "What hid the fault, and the fix we propose. Nothing is changed yet.", ("What we found", "Proposed fix"), fixes),
        plain("What comes next", 'This version is frozen. Work goes on at <a href="https://github.com/kisan-mitra-ai/kisan-mitra"><b data-n="label">github.com/kisan-mitra-ai/kisan-mitra</b></a>: fix the bot, write the blind set, ask the ministry for permission, and only then start the pilot.'),
        note("Interview angle", "<b>“All your tests passed. Why did it fail?”</b> We had tested with a stand-in for Telegram, and with the gateway running. Before a launch, send one text, one voice note and one unsafe question through the real thing."),
    ]  # fmt: skip
    return chapter(
        "09", "next", blocks, "09-kisan-mitra/docs/KNOWN_ISSUES.md and 09-kisan-mitra/README.md"
    )


PAGES = {
    "09-brief": brief,
    "09-architecture": architecture,
    "09-results": results,
    "09-incident": incident,
    "09-next": what_next,
}
