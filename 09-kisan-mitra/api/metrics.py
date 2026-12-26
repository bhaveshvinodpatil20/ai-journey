"""What the logs say: how fast, what people ask about, how often we refuse, what went wrong.

    python -m api.metrics                 # prints the numbers
    python -m api.metrics --html          # also writes outputs/dashboard.html

Only counts and times leave this file: no user code, no request id, no text.
"""

import argparse
import html
import json
import math
from collections import Counter
from pathlib import Path

from src.logs import LogStore

PROJECT = Path(__file__).resolve().parents[1]
STEPS = {
    "total": "Whole answer",
    "wait": "Queue and network",
    "asr": "Speech to text",
    "router": "Router",
    "rag": "Search and language model",
    "leaf": "Leaf check",
    "tts": "Text to speech",
}


def percentile(values: list[float], p: float) -> float:
    """The nearest-rank percentile: always a time that really happened."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(p / 100 * len(ordered)) - 1)]


def ratio(part: int, whole: int) -> float | None:
    return round(part / whole, 3) if whole else None


def summary(rows: list[dict]) -> dict:
    asks = [r for r in rows if r.get("event") == "ask"]
    good = [r for r in asks if r.get("status") == 200]
    refused = sum(bool(r.get("refused")) for r in good)
    problems = Counter(
        r["error"]
        for r in rows
        if r.get("event") in ("ask", "rejected", "error") and r.get("error")
    )
    latency = {}
    for step in STEPS:
        times = [r["seconds"][step] for r in good if step in r.get("seconds", {})]
        if times:
            latency[step] = {"n": len(times)} | {
                f"p{p}": round(percentile(times, p), 2) for p in (50, 95, 99)
            }
    votes = Counter(bool(r.get("helpful")) for r in rows if r.get("event") == "feedback")
    return {
        "days": sorted({r["time"][:10] for r in rows if "time" in r}),
        "questions": len(asks),
        "answered": len(good),
        "failed": len(asks) - len(good),
        "error_rate": ratio(len(asks) - len(good), len(asks)),
        "refused": refused,
        "refusal_rate": ratio(refused, len(good)),
        "per_day": dict(sorted(Counter(r["time"][:10] for r in asks).items())),
        "kinds": dict(Counter(r["kind"] for r in asks).most_common()),
        "intents": dict(Counter(r["intent"] for r in good).most_common()),
        "latency_seconds": latency,
        "errors": dict(problems.most_common()),
        "feedback": {"up": votes[True], "down": votes[False]},
    }


# ---------------------------------------------------------------------------------------------
# The page: one file without scripts or outside addresses, so it opens anywhere.

STYLE = """
:root { --page:#f9f9f9; --card:#fff; --ink:#191919; --soft:#666; --line:#e7e7e7; --bar:#257de0; }
@media (prefers-color-scheme: dark) { :root { --page:#0b0b0b; --card:#191919; --ink:#efefef;
  --soft:#9c9c9c; --line:#303030; --bar:#338ced; } }
* { box-sizing: border-box; }
body { margin:0 auto; padding:24px 16px; max-width:960px; background:var(--page); color:var(--ink);
  font:15px/1.5 system-ui, sans-serif; }
h1 { font-size:22px; margin:0; } h2 { font-size:15px; margin:0 0 12px; }
p { color:var(--soft); margin:4px 0 20px; }
section { background:var(--card); border:1px solid var(--line); border-radius:8px; padding:16px;
  margin-bottom:16px; overflow-x:auto; }
.tiles, .pair { display:grid; gap:16px;
  grid-template-columns:repeat(auto-fit, minmax(150px, 1fr)); }
.pair { grid-template-columns:repeat(auto-fit, minmax(300px, 1fr)); }
.tiles section { margin:0; } .tiles { margin-bottom:16px; }
.tiles b { display:block; font-size:28px; line-height:1.2; } .tiles span { color:var(--soft); }
table { border-collapse:collapse; width:100%; }
th, td { text-align:left; padding:6px 12px 6px 0; border-bottom:1px solid var(--line); }
th { color:var(--soft); font-weight:500; }
.n { text-align:right; font-variant-numeric:tabular-nums; white-space:nowrap; }
.wide { width:45%; } .bar { height:12px; min-width:2px; background:var(--bar);
  border-radius:0 4px 4px 0; }
"""


def bars(title: str, counts: dict[str, int], empty: str) -> str:
    """A bar and its number for each row, so it is a chart and a table at once."""
    most, total = max(counts.values(), default=0), sum(counts.values())
    rows = "".join(
        f"<tr title='{html.escape(name)}: {n} of {total}'><td>{html.escape(name)}</td>"
        f"<td class=wide><div class=bar style='width:{100 * n / most:.1f}%'></div></td>"
        f"<td class=n>{n}</td><td class=n>{100 * n / total:.0f}%</td></tr>"
        for name, n in counts.items()
    )
    body = f"<table>{rows}</table>" if counts else f"<p>{empty}</p>"
    return f"<section><h2>{title}</h2>{body}</section>"


def page(s: dict) -> str:
    def percent(value: float | None) -> str:
        return "–" if value is None else f"{100 * value:.0f}%"

    total = s["latency_seconds"].get("total")
    votes = s["feedback"]["up"] + s["feedback"]["down"]
    tiles = [
        (str(s["questions"]), "questions"),
        (f"{total['p50']:.1f} s" if total else "–", "median time for an answer"),
        (f"{total['p95']:.1f} s" if total else "–", "95% are faster than this"),
        (percent(s["refusal_rate"]), "of the answers are refusals"),
        (percent(s["error_rate"]), "of the questions failed"),
        (percent(ratio(s["feedback"]["up"], votes)), f"found it helpful ({votes} votes)"),
    ]
    slowest = max((v["p95"] for v in s["latency_seconds"].values()), default=0) or 1
    steps = "".join(
        f"<tr title='{STEPS[name]}: 95% within {v['p95']:.2f} s'><td>{STEPS[name]}</td>"
        f"<td class=wide><div class=bar style='width:{100 * v['p95'] / slowest:.1f}%'></div></td>"
        f"<td class=n>{v['p50']:.2f}</td><td class=n>{v['p95']:.2f}</td>"
        f"<td class=n>{v['p99']:.2f}</td><td class=n>{v['n']}</td></tr>"
        for name, v in s["latency_seconds"].items()
    )
    head = (
        "<tr><th>Step</th><th>p95</th><th class=n>p50</th><th class=n>p95</th>"
        "<th class=n>p99</th><th class=n>answers</th></tr>"
    )
    table = f"<table>{head}{steps}</table>" if steps else "<p>No answers yet.</p>"
    days = f"{s['days'][0]} to {s['days'][-1]}" if s["days"] else "no logs yet"
    return (
        "<!DOCTYPE html><html lang=en><meta charset=utf-8>"
        "<meta name=viewport content='width=device-width, initial-scale=1'>"
        f"<title>Kisan Mitra: pilot numbers</title><style>{STYLE}</style>"
        f"<h1>Kisan Mitra: pilot numbers</h1><p>{days}. Counts and times only, nothing about one "
        "person.</p><div class=tiles>"
        + "".join(f"<section><b>{n}</b><span>{html.escape(t)}</span></section>" for n, t in tiles)
        + f"</div><section><h2>Seconds for each step</h2>{table}</section><div class=pair>"
        + bars("What people ask about", s["intents"], "No answers yet.")
        + bars("Problems", s["errors"], "None.")
        + bars("How they ask", s["kinds"], "No questions yet.")
        + bars("Questions each day", s["per_day"], "No questions yet.")
        + "</div></html>"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--logs", default=str(PROJECT / "logs"))
    parser.add_argument("--html", action="store_true")
    args = parser.parse_args()
    numbers = summary(LogStore(args.logs, console=None).rows())
    print(json.dumps(numbers, indent=1))
    if args.html:
        out = PROJECT / "outputs" / "dashboard.html"
        out.parent.mkdir(exist_ok=True)
        out.write_text(page(numbers), encoding="utf-8")
        print("wrote", out)


if __name__ == "__main__":
    main()
