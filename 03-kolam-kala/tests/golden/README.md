# Golden set

A small set of examples with answers we are sure of. It catches a model that got worse; it does not
replace the test split.

**Status:** empty. Add real examples, so the quality test has something to check.

## Format

One JSON object per line in `golden.jsonl`:

| Field | Meaning |
|---|---|
| `id` | Short and unique |
| `input` | Grid and seed, for example 7x7:42 |
| `label` | a property the drawing must have, for example `rotational_symmetry` |
| `source` | Where the example comes from |
| `licence` | Its licence. If the licence forbids sharing, leave the example out |

Aim for 20 to 50 rows. Include the hard cases and anything a user reported as wrong. Never put a
golden example in the training data. Both of us check every label.

## Run it

`test_model_meets_minimum_quality` needs the weights, so it is skipped in CI and whenever
`MODEL_REPO` is not set. From the project folder:

```powershell
$env:MODEL_REPO = "ai-journey-india/kolam-kala"
$env:MODEL_VERSION = "v0.1.0"
pytest tests/golden -rs
```

The pass mark is `MIN_SCORE` in `test_golden.py`. Keep it equal to the number in "Success criteria"
in the project README.
