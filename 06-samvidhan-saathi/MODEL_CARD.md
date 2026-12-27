---
license: cc-by-4.0
language:
  - en
  - hi
library_name: transformers
pipeline_tag: question-answering
tags:
  - india
  - ai-journey
  - constitution-of-india
  - retrieval-augmented-generation
  - legal
datasets:
  - GSMS-B/constitution-of-india-json
model-index:
  - name: samvidhan-saathi-index
    results:
      - task:
          type: question-answering
          name: Retrieval of the right Article
        dataset:
          name: "40 English questions written by the authors; the index with BM25, merged and reranked"
          type: samvidhan-qa-en
          split: test
        metrics:
          - type: "recall_at_1"
            value: 0.78
            name: "Recall@1"
          - type: "recall_at_5"
            value: 0.93
            name: "Recall@5"
          - type: "mrr"
            value: 0.83
            name: "MRR"
      - task:
          type: question-answering
          name: Retrieval of the right Article
        dataset:
          name: "15 Hindi questions written by the authors; the index with BM25, merged and reranked"
          type: samvidhan-qa-hi
          split: test
        metrics:
          - type: "recall_at_1"
            value: 0.67
            name: "Recall@1"
          - type: "recall_at_5"
            value: 0.73
            name: "Recall@5"
          - type: "mrr"
            value: 0.70
            name: "MRR"
---

# Samvidhan Saathi: search index for the Constitution of India

The search index behind [Samvidhan Saathi](https://huggingface.co/spaces/rajpatil1390/samvidhan-saathi): the Constitution of
India cut into 628 chunks, with an embedding for each. Ask in English or Hindi, find the Articles, and let a small language
model answer from them with citations.

**Educational, not legal advice.** Built by Raj Patil and Bhavesh Patil as part of
[ai-journey](https://github.com/bhaveshvinodpatil20/ai-journey/tree/main/06-samvidhan-saathi).

## What is in this repo

| File | What it is |
|---|---|
| `chunks.jsonl` | 628 chunks: every Article and the Preamble, long Articles cut at their clauses. Each has the Article number, title, Part, clauses, the text and its amendment notes |
| `embeddings.safetensors` | one row of 384 numbers per chunk, made by multilingual-e5-small from `"passage: " + heading + text + notes`, normalised |
| `manifest.json` | the embedding model and its revision, the prefixes, and the edition of the text |

## The system

| | |
|---|---|
| Version | `v0.1.0` |
| Built by | Raj Patil and Bhavesh Patil |
| Text | The Constitution of India, official English text of the Legislative Department, *as on 10 September 2026*, up to the Constitution (One Hundred and Sixth Amendment) Act, 2023 |
| Search | [intfloat/multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small) (MIT, revision `614241f6`), merged with BM25 by reciprocal rank fusion, then the top 20 sorted by [cross-encoder/mmarco-mMiniLMv2-L12-H384-v1](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1) (Apache-2.0, revision `1427fd65`) |
| Answers | [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) (**Apache-2.0**, revision `851bf6e8`), not fine-tuned. Greedy decoding, at most 200 new tokens, thinking switched off |
| Prompt | answer only from the four chunks given, cite every sentence as [Art. N], answer in the question's language, and refuse in one fixed sentence when the chunks don't answer |
| Input | one question about the Constitution, in English or Hindi |
| Output | an answer with citations, or a refusal, plus the quoted chunks |

## Intended use

- **Made for:** learning what the Constitution says, and finding the Article to read.
- **Not for:** legal advice, deciding a case, or anything where a wrong answer costs someone. Read the Article itself, and
  ask a lawyer.

## Data

- **Text:** the official PDF of the [Legislative Department](https://www.legislative.gov.in/constitution-of-india/), *THE
  CONSTITUTION OF INDIA [As on 10th September, 2026]*, SHA-256 `c2e0f5f7…2608`.
- **List of Articles, titles and Parts:** [GSMS-B/constitution-of-india-json](https://huggingface.co/datasets/GSMS-B/constitution-of-india-json)
  (CC BY 4.0), revision `89ddd020`, made from the edition of 1 May 2026. We compared its text with the official one, Article
  by Article, and kept the official wording everywhere: 372 of 506 Articles were the same, the others had footnotes mixed
  in, clauses missing or only "Omitted". [The check](https://github.com/bhaveshvinodpatil20/ai-journey/blob/main/06-samvidhan-saathi/data/check.csv).
- **Licence:** CC BY 4.0, because the structure comes from the Hub copy. Under the Copyright Act, 1957, s. 52(1)(q)(ii),
  reproducing or publishing an Act of a Legislature together with a commentary or other original matter is not an
  infringement ([source](https://copyright.gov.in/Copyright_Act_1957/chapter_xi.html)). This is not legal advice.

## Evaluation

On 60 questions written by us: 40 in English and 15 in Hindi about the Constitution, and 5 that are not. Every answer is in
[`data/eval_answers.csv`](https://github.com/bhaveshvinodpatil20/ai-journey/blob/main/06-samvidhan-saathi/data/eval_answers.csv).

| Search | English: Recall@1 | Recall@5 | MRR | Hindi: Recall@1 | Recall@5 | MRR |
|---|---|---|---|---|---|---|
| BM25 | 0.62 (25/40) | 0.90 (36/40) | 0.73 | 0.00 (0/15) | 0.00 (0/15) | 0.00 |
| e5 | 0.62 (25/40) | 0.85 (34/40) | 0.72 | 0.53 (8/15) | 0.67 (10/15) | 0.61 |
| e5 and BM25, fused | 0.70 (28/40) | 0.85 (34/40) | 0.78 | 0.53 (8/15) | 0.67 (10/15) | 0.61 |
| **fused, then reranked** (used) | **0.78 (31/40)** | **0.93 (37/40)** | **0.83** | **0.67 (10/15)** | **0.73 (11/15)** | **0.70** |

| Answers | Quote only (BM25) | This system |
|---|---|---|
| Cites a right Article, English | 0.62 (25/40) | 0.85 (34/40) |
| Cites a right Article, Hindi | 0.00 (0/15) | 0.67 (10/15) |
| Refuses an off-topic question | 0.40 (2/5) | 1.00 (5/5) |
| Refuses a real question | 0.31 (17/55) | 0.11 (6/55) |
| Every claim backed by the quoted text, checked by hand | always | open: 30 answers wait for our hand check |

**Time:** on ZeroGPU, a median of 4.4 seconds of GPU per answer in English and 4.7 in Hindi (10 questions); on a laptop RTX
3050 Ti in 4-bit, 8.2 and 9.7 seconds (all 60).

## Limits and risks

- **It can make things up.** The model may add a claim that the quoted Article doesn't support, or cite the wrong Article.
  The app always shows the quoted text, so a reader can check.
- **Amendments after the edition** of 10 September 2026 are missing, and so are court judgments, which change what many
  Articles mean in practice (for example the basic structure doctrine, or the judgment that struck down the NJAC, whose
  Articles 124A to 124C are still printed).
- **Only the Articles and the Preamble.** The Schedules (the lists of subjects, languages, the anti-defection rules) are not
  in the index, so questions about them get a refusal or a wrong Article.
- **Hindi** questions are searched against the English text. That works for most, but less well than English (Recall@5
  0.73 against 0.93), and the Hindi of the answers is simple and sometimes clumsy.
- **Everyday words** that the Constitution doesn't use, such as "Lok Sabha" or "President's rule", are not found, and the
  model may then cite a similar Article, as Article 172 (State Legislatures) for the Lok Sabha.
- **e5 reads 512 tokens.** For 66 of 628 chunks, the end of the amendment notes is cut off when embedding; the text itself
  always fits.
- **Our evaluation is small:** 60 questions written by us. A difference of one question is 2.5 points in English and 7 in
  Hindi.

## How to use it

```python
from huggingface_hub import snapshot_download

folder = snapshot_download("ai-journey-india/samvidhan-saathi-index", revision="v0.1.0")
```

Then `src.rag.load_index(folder)` in [our repo](https://github.com/bhaveshvinodpatil20/ai-journey/tree/main/06-samvidhan-saathi)
gives the chunks and embeddings, and `src.rag.Retriever` and `src.rag.answer` do the rest.
