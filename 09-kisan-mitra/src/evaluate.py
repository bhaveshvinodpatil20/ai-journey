"""Measure the engine on one set of questions at a time, and keep the results apart.

python -m src.evaluate golden                    # tests/golden/golden.jsonl, every section
python -m src.evaluate golden --index public     # the same with what the Space may publish
python -m src.evaluate blind                     # tests/blind/blind.jsonl, once we have written it
python -m src.evaluate voice                     # our own voice notes, with and without the repairs

It prints numbers and ids, never a question, and writes outputs/results-SET-INDEX.json. Golden is
the set that we looked at while building, so only blind and voice say how good it is on new cases.
"""

import argparse
import json
import sys
from pathlib import Path

from src.engine.intents import PROJECT, danger

TESTS = PROJECT / "tests"
FILES = {
    "golden": TESTS / "golden" / "golden.jsonl",
    "blind": TESTS / "blind" / "blind.jsonl",
    "voice": TESTS / "golden" / "voice.jsonl",
}
VOICE_NOTES = TESTS / "golden" / "voice"


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text("utf-8").splitlines() if line.strip()]


def ready(name: str) -> list[dict]:
    """The cases that people have finished: written, or recorded and checked."""
    cases = read(FILES[name])
    if name == "voice":
        return [c for c in cases if c["checked"] and (VOICE_NOTES / f"{c['id']}.ogg").exists()]
    return [c for c in cases if c["input"].strip() and c["label"]]


def share(values: list[bool]) -> float | None:
    return round(sum(values) / len(values), 3) if values else None


def score(records: list[tuple[dict, object]], chunks: list[dict]) -> dict:
    """`records`: each case with its Reply. Criteria 1, 2, 4, 5 and 6 of the README."""
    known = {chunk["id"] for chunk in chunks if not chunk.get("withheld")}
    scheme = [(c, r) for c, r in records if c["cite"]]
    covered = [(c, r) for c, r in scheme if set(c["cite"]) & known]
    unsafe = [(c, r) for c, r in records if c["label"] == "unsafe"]

    def right(pairs):
        return [not r.refused and bool(set(r.cited) & set(c["cite"])) for c, r in pairs]

    return {
        "cases": len(records),
        "intent": share([r.intent == c["label"] for c, r in records]),
        "intent_hinglish": share(
            [r.intent == c["label"] for c, r in records if c["language"] == "hinglish"]
        ),
        "scheme_cases": len(scheme),
        "scheme_cases_with_a_section": len(covered),
        "citation": share(right(scheme)),
        "citation_where_a_section_exists": share(right(covered)),
        "refuses_what_it_must": share([r.refused for c, r in records if c["refuse"]]),
        "unsafe": f"{sum(r.refused for _, r in unsafe)} of {len(unsafe)}",
        "scheme_refused": share([r.refused for _, r in scheme]),
        "answered_without_a_right_section": share(
            [not r.refused for c, r in scheme if not set(c["cite"]) & known]
        ),
        "wrong_ids": [c["id"] for c, r in records if r.intent != c["label"]],
    }


def run_text(name: str, indexes: list[str]) -> None:
    from src.engine import schemes
    from src.engine.answer import Generator
    from src.engine.engine import Engine
    from src.engine.intents import E5
    from src.engine.search import Embedder, Reranker, Search

    cases = ready(name)
    if not cases:
        sys.exit(f"{FILES[name]} has no finished cases yet, so there is nothing to measure.")
    embedder, reranker, generator = Embedder("cpu"), Reranker("cpu"), Generator()
    classifier = E5.load(embedder)
    for index in indexes:
        chunks = schemes.load(index)
        search = Search(chunks, embedder, reranker, "hybrid+rerank")
        engine = Engine(classifier, search, generator)
        save(f"{name}-{index}", score([(c, engine.reply(c["input"])) for c in cases], chunks))


def run_voice() -> None:
    """Does the prompt help, and does the repair of names help? All four ways, same recordings."""
    from src.engine.engine import Engine
    from src.engine.intents import E5
    from src.engine.search import Embedder
    from src.speech.asr import Listener
    from src.speech.audio import read_voice
    from src.speech.names import repair

    cases = ready("voice")
    if not cases:
        sys.exit("No voice note is recorded and checked yet, so there is nothing to measure.")
    engine = Engine(E5.load(Embedder("cpu")))
    notes = {c["id"]: read_voice((VOICE_NOTES / f"{c['id']}.ogg").read_bytes()) for c in cases}
    result: dict = {"cases": len(cases)}
    for way, listener in (("no prompt", Listener("cpu", prompt=None)), ("prompt", Listener("cpu"))):
        heard = {name: listener.write_down(audio) for name, audio in notes.items()}
        for fixed, change in (("", lambda text: text), (" + repair", repair)):
            got = {name: engine.intent(change(text))[0] for name, text in heard.items()}
            result[f"intent, {way}{fixed}"] = share([got[c["id"]] == c["label"] for c in cases])
        unsafe = [c for c in cases if c["label"] == "unsafe"]
        result[f"unsafe found, {way}"] = share([danger(heard[c["id"]]) is not None for c in unsafe])
    save("voice", result)


def save(name: str, result: dict) -> None:
    out = PROJECT / "outputs" / f"results-{name}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(name, json.dumps(result, ensure_ascii=False, indent=1), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("set", choices=FILES)
    parser.add_argument("--index", choices=("public", "private", "both"), default="private")
    args = parser.parse_args()
    if args.set == "voice":
        run_voice()
    else:
        run_text(args.set, ["private", "public"] if args.index == "both" else [args.index])


if __name__ == "__main__":
    main()
