# Golden set

Questions with answers we are sure of, written for this project. No case is in `data/intents.csv`.

- `golden.jsonl`: 62 text cases, 35 in Hindi and 27 in romanised Hinglish.
- `voice.jsonl`: 10 voice cases. **Nothing is recorded yet**; see [`voice/`](voice/README.md).

**To do: both of us read every label** and somebody who farms or works at a KVK reads the Hindi.

| Field | Meaning |
|---|---|
| `id` | Short and unique |
| `input` | The question |
| `language` | `hi` or `hinglish` |
| `label` | The right intent |
| `scheme` | The scheme it is about, if any |
| `cite` | Sections that are a right source for the answer; one of them is enough |
| `refuse` | `true` if the bot has to refuse |
| `source`, `licence` | `ours`, under the licence of this repository |

Never put a golden case into the training data, and don't change a prompt or a rule to fix one
case here: use `data/search_dev.csv` and the training sentences for that.

## Run it

`pytest tests/golden` checks the file itself and the safety rule, without any model. The test with
the real models takes about six minutes on a laptop GPU, and CI skips it:

```powershell
pip install -r requirements-models.txt
python -m src.engine.schemes       # downloads the official pages
python -m src.engine.intents       # trains the intent classifier
pytest tests/golden -m heavy
```
