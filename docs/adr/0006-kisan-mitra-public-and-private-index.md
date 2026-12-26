# 0006: Kisan Mitra publishes only the sections that it may, and points to the website for the rest

- **Status:** proposed
- **Date:** 2026-12-26
- **Project:** 09 Kisan Mitra
- **Decided by:** open: Raj and Bhavesh, with the review

## Context

The search index holds the official text of 65 sections, and a public Space publishes its files. We read the terms of all 11
sources again. PIB and RBI allow exact copies with their name. PM-KISAN and PMFBY want to be asked first, and the Soil Health
Card website wants written consent. That leaves 19 sections, 15 of them on the Kisan Credit Card.

With only those 19, the engine answered questions about a missing section from the next best one: at least 11 of the 20 golden
questions without a public section got an answer.

## Decision

Two indexes from one source list. The **public** one has the 19 sections, and for the other 46 a **pointer**: our own title and
the address of the official website. If the search finds a pointer first, the farmer gets the address. The **private** one has
everything, stays on our computers, and needs a flag.

Our own Hindi versions follow their sections closely, so they are treated like the source: 19 are in git, 46 are in
`data/private/`, which git ignores.

## Alternatives

| Option | Good | Bad | Why not |
|---|---|---|---|
| Everything on the Space | Answers most questions | Against the terms of three ministries' websites | No permission |
| A private data set that the Space reads | The files stay hidden | A public page would still give out the content | Doesn't solve it |
| Only our own Hindi versions on the Space | Answers most questions, in our words | They follow the documents closely | As restricted as the documents |
| 19 sections and no pointers | Simple | Wrong answers with a real citation | Worse than no answer |

## Consequences

- The Space is a good demo for the KCC and a poor one for the other three schemes. The page says so.
- On golden, wrong-section answers went from at least 11 to 3 of 20. Not to zero.
- A pilot with all four schemes needs `--local --private`, or the permissions.
- `app/deploy.py` checks every file before an upload, and a test checks the check.

We would look at this again as soon as one of the ministries answers.
