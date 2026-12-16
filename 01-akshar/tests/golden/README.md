# Golden set

A small set of examples with answers we are sure of. It catches a model that got worse; it does not
replace the test split.

**Status:** 50 images from the test split of the UCI Devanagari set (CC BY 4.0), so no model has trained
on them. One per class, drawn at random (seed 42), plus a second ङ, ध, प and म: the letters that the
baseline mixed up most on the validation split. They were drawn before either model had seen them.

To do: both of us still have to go through the labels by eye.

## Format

One JSON object per line in `golden.jsonl`:

| Field | Meaning |
|---|---|
| `id` | Short and unique |
| `input` | Path of the image file relative to this folder, for example `files/akshar-01.jpg` |
| `label` | one character, for example `क` |
| `source` | Where the example comes from |
| `licence` | Its licence. If the licence forbids sharing, leave the example out |

Aim for 20 to 50 rows. Include the hard cases and anything a user reported as wrong. Never put a
golden example in the training data. Both of us check every label.

## Run it

`test_model_meets_minimum_quality` needs the weights, so it is skipped in CI and whenever
`MODEL_REPO` is not set. From the project folder:

```powershell
$env:MODEL_REPO = "ai-journey-india/akshar-cnn"
$env:MODEL_VERSION = "v0.1.0"
pytest tests/golden -rs
```

The pass mark is `MIN_SCORE` in `test_golden.py`. Keep it equal to the number in "Success criteria"
in the project README.
