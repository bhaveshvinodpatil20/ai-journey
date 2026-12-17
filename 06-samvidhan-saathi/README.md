# 06 · Samvidhan Saathi: questions about the Constitution

Answers questions about the Constitution of India and cites the Article.

**Status:** not started · **Demo:** TODO · **Model:** TODO

**Baseline and demo app:** Bhavesh · **Challenger, evaluation and README:** Raj

## Baseline vs Challenger

| | Baseline | Challenger |
|---|---|---|
| **Owner** | Bhavesh | Raj |
| **Idea** | BM25 search that quotes the best matching Article | multilingual-e5-small embeddings with a small instruct model that must cite its source |
| **Also does** | demo app | evaluation and this README |
| **Notebook** | [baseline.ipynb](notebooks/baseline.ipynb) | [challenger.ipynb](notebooks/challenger.ipynb) |

Both models meet in one shared notebook, [evaluation.ipynb](notebooks/evaluation.ipynb): same test
split, same metric, same machine.

Lessons behind it: 14 Embeddings · 18 Transformers · 20 Language models.

## Data

**Check the text before indexing it.** Compare every Article in the Hub copy with the official text from the [Legislative Department](https://legislative.gov.in/constitution-of-india/), fix or drop what differs, and write down which amendment the text is current to. An assistant that quotes the wrong law is worse than none.

| Dataset | Licence | Used for | Rows used |
|---|---|---|---|
| [GSMS-B/constitution-of-india-json](https://huggingface.co/datasets/GSMS-B/constitution-of-india-json) | CC BY 4.0 (Hub tag, checked 2026-12-16) | Search index, after the check | TODO |

Raw files go in `data/raw/`, which git ignores.

## Run it

From this folder, with the virtual environment active:

```powershell
pip install -e .. -r requirements.txt
pytest                             # fast tests, no weights needed
python app/app.py                  # demo at http://localhost:7860
```

How to publish the model and the demo is in [CONTRIBUTING.md](../CONTRIBUTING.md#publishing).

## Results

| | Baseline | Challenger |
|---|---|---|
| Quality (recall@3 for the right Article, plus the share of answers with a correct citation) | TODO | TODO |
| CPU latency, p95 | TODO | TODO |
| Size | TODO | TODO |

**Which one ships, and why:** TODO

## Teach-back

Each of us explains the part the **other** person built, in our own words and without notes. If it
doesn't make sense yet, we go through the code together and write it again.

- **Raj explains the baseline:** TODO
- **Bhavesh explains the challenger:** TODO
- **What surprised us:** TODO
