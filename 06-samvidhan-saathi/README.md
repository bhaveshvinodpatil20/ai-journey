# 06 · Samvidhan Saathi: questions about the Constitution

Ask a question about the Constitution of India, in English or Hindi, and get the answer with the Article it comes from, quoted.

**Status:** published, `v0.1.0` · **Demo:** [try it](https://huggingface.co/spaces/rajpatil1390/samvidhan-saathi) · **Search index and model card:** [samvidhan-saathi-index](https://huggingface.co/ai-journey-india/samvidhan-saathi-index)

**Baseline and demo app:** Bhavesh · **Challenger, evaluation and README:** Raj

**Educational tool, not legal advice.**

> **The main lesson:** finding the right Article is most of the work. With a small reranker, a right Article is among the
> first five for 93% of our English questions and 73% of the Hindi ones, and a model of 4 billion weights then cites one in
> 85% and 67% of its answers. Keyword search is nearly as good in English and useless in Hindi. Both fail on words the
> Constitution doesn't use, such as "Lok Sabha", and the model sometimes cites the Article next to the right one.

## Results

All on the same 60 questions, [written by us](tests/README.md), in [03_evaluation.ipynb](notebooks/03_evaluation.ipynb). 55 are
about the Constitution (40 in English, 15 in Hindi), 5 are not. In brackets: how many questions.

**Search: is a right Article first, or among the first five?**

| | English: Recall@1 | Recall@5 | MRR | Hindi: Recall@1 | Recall@5 | MRR | CPU time |
|---|---|---|---|---|---|---|---|
| BM25 (baseline) | 0.62 (25/40) | 0.90 (36/40) | 0.73 | 0.00 (0/15) | 0.00 (0/15) | 0.00 | 1 ms |
| dense, multilingual-e5-small | 0.62 (25/40) | 0.85 (34/40) | 0.72 | 0.53 (8/15) | 0.67 (10/15) | 0.61 | 12 ms |
| hybrid (both, by reciprocal rank fusion) | 0.70 (28/40) | 0.85 (34/40) | 0.78 | 0.53 (8/15) | 0.67 (10/15) | 0.61 | 11 ms |
| **hybrid + reranker** | **0.78 (31/40)** | **0.93 (37/40)** | **0.83** | **0.67 (10/15)** | **0.73 (11/15)** | **0.70** | 1.5 s |

**MRR** is the mean of 1 / the rank of the first right Article, 0 if it isn't in the first ten. Before running it we decided
that the reranker goes in only if it adds 5 points of Recall@5 in both languages: it added 7.5 and 6.7.

**Answers: quote only (BM25) against RAG**

| | Quote only | RAG |
|---|---|---|
| Cites a gold Article, English | 0.62 (25/40) | **0.85 (34/40)** |
| Cites a gold Article, Hindi | 0.00 (0/15) | **0.67 (10/15)** |
| Refuses a real question, English | 0.05 (2/40) | 0.07 (3/40) |
| Refuses a real question, Hindi | 1.00 (15/15) | 0.20 (3/15) |
| **Refuses an off-topic question** | 0.40 (2/5) | **1.00 (5/5)** |
| Cites only Articles it was given | always | 1.00 (55/55) |
| Answers in the question's language | - | 1.00 (55/55) |
| **Every claim backed by the quoted text**, checked by hand | always: it is a quote | **open: our hand check of 30 answers** |

"Cites a gold Article" counts a refusal as wrong. For the hand check, each of us scores 30 RAG answers on our own (20 English,
10 Hindi, drawn at random): yes, partly or no. No language model judges anything. The sheet is
[`data/faithfulness.csv`](data/faithfulness.csv), and the last cells of the evaluation notebook count it once it is filled in.

**Time and size**

| | Quote only | RAG on our laptop (4-bit, RTX 3050 Ti) | RAG on the Space (bfloat16, ZeroGPU) |
|---|---|---|---|
| Search | 0.5 ms on the CPU | 1.9 s on the CPU, nearly all of it the reranker | under 0.5 s on the GPU |
| **GPU seconds per answer**, median | 0 | 8.2 in English, 9.7 in Hindi | **4.4 in English, 4.7 in Hindi** |
| GPU seconds, slowest | 0 | 19 (p95) | 6.1 (of 10) |
| Tokens written per second | - | 8 | 26 |
| Size | the chunks, 0.7 MB | e5 and the reranker 0.5 GB each, Qwen3.5-4B 3.1 GB in 4-bit | the same, Qwen3.5-4B 9.3 GB |

The laptop numbers are for all 60 questions; the Space's for 10 of them (5 English, 5 Hindi), timed through its API. The
Space runs on a slice of an RTX PRO 6000. A free Hugging Face account has 5 minutes of GPU a day, so about 60 answers.

**Which one ships, and why:** both, in one app. **RAG answers by default**: it reads Hindi, uses everyday words in its
answers, and refuses what the Constitution doesn't cover. **Quote only** is a switch next to it: it uses no GPU time, can't
make anything up, and takes over when the day's GPU time runs out.

**Where RAG goes wrong** (the details are in the notebook):

- "Lok Sabha" and "President's rule" are not in the Constitution's English. No search found Article 81, 83 or 356 for
  them, and for the Lok Sabha's five years the model cited Article 172, which is about the State Legislatures.
- It cited the Article next to the right one: the Supreme Court's 65 years with Article 217, the High Courts' Article.
- Twice it wrote "Article 24" in the sentence instead of [Art. 24], so the app makes no link of it.
- One Hindi refusal named Article 239A, which it hadn't been given and which is wrong. And with the Preamble's amendment
  note in front of it, it still refused to say which amendment added "socialist" and "secular".

## What we learned

- **Check the data before indexing it.** A quarter of the Articles in the Hub copy differed from the official text, and the
  copy was made from an edition four months older. Reading the official PDF well took more work than BM25: font sizes to tell footnotes from text, and
  white boxes that hide corrected words.
- **Search decides.** When the search put a right Article in front of the model, it cited one in 44 of 48 answers; when it
  didn't, never. 7 of the 11 wrong answers began with a search that missed.
- **Embeddings cross languages, keywords don't.** e5 puts a Hindi question next to the English Article. BM25 can't, and in
  English it is as good as e5 alone.
- **A reranker is worth it** here: it reads question and Article together, instead of comparing two vectors made apart. On
  the laptop's CPU it costs 1.5 seconds a question, on the Space's GPU a fraction of that.
- **Everyday words are the gap.** People say "Lok Sabha" and "President's rule"; the Constitution says "House of the People"
  and "failure of constitutional machinery". Adding such names to the chunk headings would be our next step.
- **A small model follows rules most of the time, not always.** It wrote its citations as [Art. N] in all but 2 of its 49
  answers to real questions and refused every off-topic question. But it explained its refusals instead of giving the one
  fixed sentence, and once named an Article it hadn't been given.
- **Hindi costs more.** The same question is 9 tokens in English and 14 in Hindi, and the Hindi answers are clumsier.
- **ZeroGPU has a rule we learned the hard way.** With the language model on ZeroGPU's emulated CUDA, running e5 on the CPU in
  the main process left the GPU worker without a GPU: "No CUDA GPUs are available". We found it by putting small test apps on
  the Space, one change at a time. Now every model is on the GPU, and search and answer run in one `@spaces.GPU` call.
- **Check which Python runs the notebook.** Our first runs used another Python on the laptop, with an older torch. Each
  notebook prints its torch version, and that is how we noticed.

**What we would do next:** finish the hand check of faithfulness; add everyday names to the chunks; add the Schedules; ask
people who didn't build it to write the questions; and try a larger model for better Hindi.

## Baseline vs Challenger

| | Baseline | Challenger |
|---|---|---|
| **Owner** | Bhavesh | Raj |
| **Idea** | BM25 keyword search over an inverted index, which quotes the best-matching Article word for word. No language model | multilingual-e5-small embeddings, merged with BM25, and a small instruct model, Qwen3.5-4B, that may only answer from the Articles found and must cite them |
| **Also does** | demo app | evaluation and this README |
| **Notebook** | [01_bm25.ipynb](notebooks/01_bm25.ipynb) | [02_rag.ipynb](notebooks/02_rag.ipynb) |

Both meet in one shared notebook, [03_evaluation.ipynb](notebooks/03_evaluation.ipynb): the same 60 questions, the same
laptop.

Lessons behind it: 14 Embeddings · 18 Transformers · 20 Language models, and the extra X4 on comparing embeddings.

## Data

| Source | Licence | Used for | Rows used |
|---|---|---|---|
| [The Constitution of India](https://www.legislative.gov.in/constitution-of-india/), official English PDF of the Legislative Department, *as on 10 September 2026*, up to the Constitution (One Hundred and Sixth Amendment) Act, 2023 | see below | The text of every Article, and its amendment notes | 506 Articles and the Preamble |
| [GSMS-B/constitution-of-india-json](https://huggingface.co/datasets/GSMS-B/constitution-of-india-json), revision `89ddd020` | CC BY 4.0 (checked 2026-12-22) | The list of Articles, their titles and Parts | 506 Articles |
| [`tests/qa_eval.csv`](tests/qa_eval.csv), **written by us** | MIT, like our code | Evaluation only | 60 questions |

**Publishing the text.** Under the Copyright Act, 1957, s. 52(1)(q)(ii), reproducing or publishing an Act of a Legislature
is not an infringement if it comes together with a commentary or other original matter
([source](https://copyright.gov.in/Copyright_Act_1957/chapter_xi.html)). We publish it with our own chunking, headings and
answers. This is not legal advice.

**We checked the text before indexing it.** The Hub copy says it was made from the official PDF of 1 May 2026. We downloaded
the current official PDF (SHA-256 `c2e0f5f7…2608`), read it with font sizes to tell the text from the footnotes and the
footnote marks, cut it into Articles with the Hub's list as anchors, and compared all 506 Articles word for word,
ignoring punctuation and footnote marks ([`src/constitution.py`](src/constitution.py), the result in
[`data/check.csv`](data/check.csv)):

| What we found in the Hub copy | Articles |
|---|---|
| The same words as the official text | 372 |
| Only "Omitted", without the amendment that omitted it | 34 |
| Footnote text or other words mixed into the Article | 33 |
| A few words differ | 29 |
| Words or whole clauses missing | 18 |
| Stray footnote numbers | 8 |
| Words missing and others mixed in | 7 |
| Words run together or split | 2 |
| Changed since May: Kerala is now Keralam | 2 |
| Not printed on its own (Article 238, in the omitted Part VII) | 1 |
| **All** | **506** |

Some of these were serious. Article 393 read "This Constitution may be called ." Article 287 had lost most of its text, and
a footnote stood in its place. Article 168 had lost "Tamil Nadu, Telangana and Uttar Pradesh, two Houses; (b) in other
States, one House". **We use the official wording for every Article**, with the amendment notes from its footnotes, which
the Hub copy doesn't have.

**Between May and September 2026 two Articles changed:** Kerala is now Keralam in Articles 31A and 290A (Kerala
(Alteration of Name) Act, 2026, in force from 25 August 2026). We found this by reading the Hub's own copy of the May PDF
with the same code. Everything else differed only in spacing. A note to Article 124 also says that the Supreme Court now
has 37 judges besides the Chief Justice (Supreme Court (Number of Judges) Amendment Act, 2026); in May it said 33.

Things to know about the official PDF: some footnotes were corrected by painting a white box over the old words and
printing new ones on top, so both are in the file and we drop what a box covers. Part VII, with Article 238, is printed
only as "omitted", so we keep the Hub's row for it.

**Chunks.** One chunk per Article, with its number, title and Part. An Article longer than 1,500 characters is cut at its
clauses, (1), (2) ..., and a clause that is still too long at its sub-clauses: 628 chunks from 507 texts. Every chunk
starts with a heading such as "Article 21A. Right to education (Part III: Fundamental Rights)." and ends with its
amendment notes, so a question about an amendment can find it.

The Schedules are not in the index.

Raw files go in `data/raw/`, which git ignores.

## Run it

From this folder, with the virtual environment active:

```powershell
pip install -e .. -r requirements.txt
pytest                             # fast tests, no weights or data needed
python -m src.constitution         # download both texts, check every Article, write the chunks
python app/app.py                  # demo at http://localhost:7860, with the index from the Hub
```

`python app/app.py` loads the search index from the Hub. Set `INDEX_DIR` to a folder that `02_rag.ipynb` saved to use your
own. *Explain* needs an NVIDIA GPU: on a laptop the model runs in 4-bit, about 3 GB.

To publish a new version, follow [CONTRIBUTING.md](../CONTRIBUTING.md#publishing), then:

```powershell
hf upload ai-journey-india/samvidhan-saathi-index outputs/samvidhan-saathi-index .
hf upload ai-journey-india/samvidhan-saathi-index MODEL_CARD.md README.md
hf repos tag create ai-journey-india/samvidhan-saathi-index v0.1.0
```

Set the tag *after* the uploads, then in `INDEX_VERSION` in `src/rag.py`. The Space is the `app` folder at its top level,
with [`src`](src) and the shared [`common`](../src/common) next to it:

```powershell
hf upload rajpatil1390/samvidhan-saathi app . --repo-type space
hf upload rajpatil1390/samvidhan-saathi src src --repo-type space --include "*.py"
hf upload rajpatil1390/samvidhan-saathi ../src/common common --repo-type space --include "*.py"
```

## Teach-back

Each of us explains the part the **other** person built, in our own words and without notes. If it
doesn't make sense yet, we go through the code together and write it again.

### Raj explains BM25 and the inverted index

> **Draft: rewrite in your own words.** Raj still has to do this without notes.

Bhavesh's search works like the index at the back of a textbook. Before anyone asks anything, it reads all 628 pieces of
the Constitution once and writes down, for every word, which pieces it is in and how often. That list is the inverted
index. A question then doesn't read the Constitution again: it only looks up its own few words.

Every word of the question gives a piece some points, and the piece with the most points wins. Three things decide how
many. A rare word is worth a lot: "untouchability" is in one piece, so finding it means a great deal, while "State" is in
388 and means almost nothing. That is the idf. A word that a piece repeats is worth more, but each time a little less,
so that five times "Governor" doesn't beat everything else. And a long piece is held back a bit, because it contains more
words just by being long.

The winner is quoted exactly as it stands, so the answer can't contain anything the Constitution doesn't say. When even
the winner has few points, below 7, the app says it found nothing. Bhavesh chose that 7 on sixteen questions he made up.

Its weakness is that it counts and doesn't understand. "Who appoints the Governor?" brought the Advocate-General first,
because that Article says "Governor" and "appoint" and is short. "Lok Sabha" never finds "House of the People", and a
question in Hindi finds nothing at all.

### Bhavesh explains embeddings and RAG

> **Draft: rewrite in your own words.** Bhavesh still has to do this without notes.

My BM25 looks for the same words. Raj's search looks for the same meaning. A model called e5 turns every piece of the
Constitution into 384 numbers, a place on a map, and it learned from texts in a hundred languages which ones belong
together. So "राज्यपाल" lands close to "Governor" although they share no letter. The question gets its 384 numbers too,
and the pieces closest to it win: the cosine measures how much two of them point the same way. Raj also asks my BM25 and
merges the two lists by their ranks, so a piece that both like comes first. Then a small reranker reads the question
together with each of the top twenty pieces and sorts them again, which is slower but sharper than comparing two lists of
numbers made apart.

Then a language model writes the answer. It doesn't read words but tokens, pieces of words, and Hindi needs more of them
than English, so a Hindi answer takes longer. It can only look at what fits into its context window: the rules, the four
pieces that the search found, and the question. It writes one token at a time, and at each step every token in its list
has a probability. The temperature decides how adventurous the choice is. Raj always takes the most likely token, so the
same question always gets the same answer.

The rules say: use only these Articles, put [Art. N] after every sentence, answer in the language of the question, and if
the Articles don't answer it, say exactly this one sentence. That is RAG: first retrieve, then generate from what was
retrieved. The model can still add something that isn't in the text, which is why we check its answers against the quoted
Articles by hand.
