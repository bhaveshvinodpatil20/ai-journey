# 05 · Bhasha Bodh: what a Hindi sentence asks for

Type a request in Hindi or Hinglish, and it names what you want: an alarm, the weather, a song, or one of 57 other things.

**Status:** published, `v0.1.0` · **Demo:** [try it](https://huggingface.co/spaces/ai-journey-india/bhasha-bodh) · **Models:** [bi-GRU](https://huggingface.co/ai-journey-india/bhasha-bodh-gru), [MuRIL](https://huggingface.co/ai-journey-india/bhasha-bodh-muril)

**Baseline and demo page:** Raj · **Challenger, evaluation and README:** Bhavesh

> **The main lesson:** on Hindi, simply counting words is almost as good as a model 30 times as large. Write the same requests in
> Latin letters, and the counting falls from 81% to 22%. MuRIL still gets 85%, because it had read both scripts before.

## Results

All models on the same sentences, measured in [04_evaluation.ipynb](notebooks/04_evaluation.ipynb) on one laptop (CPU: 8 cores,
16 threads):

| | TF-IDF + logistic regression | word2vec average + logistic regression | bi-GRU | MuRIL |
|---|---|---|---|---|
| **Hindi test**, macro-F1 | 0.787 (0.765 to 0.809) | 0.685 (0.660 to 0.711) | 0.784 (0.760 to 0.814) | **0.839** (0.818 to 0.866) |
| **Hindi test**, accuracy | 0.834 (0.820 to 0.848) | 0.753 (0.737 to 0.769) | 0.821 (0.807 to 0.835) | **0.870** (0.857 to 0.882) |
| Hindi test, F1 on the 10 rarest | 0.543 | 0.369 | 0.567 | **0.668** |
| Ours in Devanagari, accuracy | 0.808 (0.742 to 0.875) | 0.742 (0.667 to 0.808) | 0.817 (0.750 to 0.883) | **0.933** (0.883 to 0.975) |
| **Ours in Hinglish**, macro-F1 | 0.197 (0.126 to 0.243) | 0.042 (0.008 to 0.065) | 0.253 (0.170 to 0.298) | **0.835** (0.757 to 0.881) |
| **Ours in Hinglish**, accuracy | 0.217 (0.142 to 0.300) | 0.050 (0.017 to 0.092) | 0.267 (0.183 to 0.350) | **0.850** (0.783 to 0.908) |
| Size | 31.8 MB | 1.3 MB | 2.0 MB | 950 MB |
| Browser file | - | - | **1.0 MB** | 142.8 MB (int8) |
| CPU time for one sentence, p95 | 1.4 ms | **0.1 ms** | 1.4 ms | 28.6 ms |
| CPU time with ONNX, p95 | - | - | **0.3 ms** | 9.6 ms |
| In a browser on the same laptop, median and p95 | - | - | **0.2 and 0.3 ms** | 178 and 206 ms |

**Hindi test:** the 2,974 official test sentences of MASSIVE. **Ours:** 120 sentences [written by us](tests/README.md), each one in
both scripts. **macro-F1** is the average over all intents, so a rare one counts as much as a common one. In brackets: where 95% of
the scores fall when we draw the test sentences again at random. The size of the two logistic regressions is that of the saved
Python objects.

**Which one ships, and why:** both, and the page starts with the **GRU**. It answers at once and is a 1 MB download. **MuRIL** is
better everywhere, and the only one that reads Hinglish, but nobody should download 143 MB without being asked. So the page says
what the GRU can't do and offers MuRIL next to it, with its size.

**The slots** (which words are the time, the place, the song?) are a stretch goal in
[03_slots_ner.ipynb](notebooks/03_slots_ner.ipynb): F1 0.740 on the Hindi test. They are not on the page, because they would need a
second model as large as MuRIL.

**What gets mixed up:** most often `general_quirky`, the drawer for small talk and everything else, with facts, news and the
calendar. Then `calendar_set` with `calendar_query`, and `play_radio` with `play_music`. For 8% of the Hindi test, TF-IDF, the GRU and
MuRIL are all wrong. Some of those labels are odd: "आज कितनी तारीख है" (what is the date today) is labelled `calendar_query`.

## What we learned

- **The domain shift again, and this time we can see its cause.** In [02](../02-fasal-doctor/README.md) the photos changed from the lab
  to the field, in [04](../04-sadak-suraksha/README.md) from other countries to India. Here only the letters change. The same 120
  requests in Devanagari are no problem for any model that can cope with the test. In Latin letters, the models that learned from our
  data alone can't read them.
- **What a model read before counts.** We taught MuRIL nothing about Hinglish. But even before our training, 97% of our Hinglish
  sentences lie closest to their own Devanagari twin in MuRIL. So what it learns about "मौसम" it also learns about "mausam".
- **Try counting first.** TF-IDF beat our word2vec average clearly, and the GRU didn't beat it. In short requests one word often gives
  everything away.
- **Pieces of words help with Hindi spelling.** "बत्तियाँ" and "बत्तियां" are two different words for a word counter, but share most of
  their pieces. Words and pieces together were best. One trap: the normal setting of scikit-learn cuts Hindi words at their vowel signs.
- **word2vec has one point for each word.** It found weekdays, cities and hours by itself. But "दो" ended up far from the other hours,
  because it also makes requests polite: "लगा दो". MuRIL gives a word another vector in each sentence.
- **Look inside when a training fails.** Our first slot model learned nothing at all. The reason was MuRIL's last layer, where all words
  of a sentence look nearly the same. One layer earlier it worked.
- **There is more than one int8.** The simple way changed 8% of MuRIL's answers. With finer steps, at nearly the same size, it was 0.3%.
- **A percentage is not a promise.** MuRIL gives at least 50% to 99% of its answers, and is right in 88% of those.

**What we would do next:** collect real Hinglish messages, with consent, instead of writing our own. Give the model an answer for "none
of these". Train one MuRIL for intents and slots together. And try turning Latin letters into Devanagari first, which might make the
1 MB model useful for Hinglish.

**For the capstone:** MASSIVE has the intents of a **voice assistant**: alarms, lights, music. [Kisan Mitra](../09-kisan-mitra/README.md)
can take over the method and the starting point, MuRIL, but not this model. Farmers ask about pests, prices, sowing and government
schemes. None of those is among the 60, only the weather is. It needs a list of **its own farm intents**, examples for each in both scripts, and an
intent for "I don't know, ask a person".

## Baseline vs Challenger

| | Baseline | Challenger |
|---|---|---|
| **Owner** | Raj | Bhavesh |
| **Idea** | three steps: count words with TF-IDF, then word vectors with a map of them, then a small GRU that reads them in order | MuRIL, a BERT that has read 17 languages, fine-tuned on our 60 intents |
| **Also does** | demo page | evaluation and this README |
| **Notebook** | [01_baselines.ipynb](notebooks/01_baselines.ipynb) | [02_muril.ipynb](notebooks/02_muril.ipynb), [03_slots_ner.ipynb](notebooks/03_slots_ner.ipynb) |

All models meet in one shared notebook, [04_evaluation.ipynb](notebooks/04_evaluation.ipynb): same sentences, same metrics, same
machine. All of them get the sentences in the same spelling.

Lessons behind it: 13 Text representation · 14 Embeddings · 16 RNNs · 18 Transformers · 19 Named entity recognition.

## Data

| Dataset | Licence | Used for | Sentences used |
|---|---|---|---|
| [AmazonScience/massive](https://huggingface.co/datasets/AmazonScience/massive), `hi-IN`, by FitzGerald and others at Amazon (2022), [arXiv:2204.08582](https://arxiv.org/abs/2204.08582) | CC BY 4.0 (checked 2026-12-21) | Training and test | all 16,521 |
| [`tests/hinglish_test.csv`](tests/hinglish_test.csv), **written by us** | MIT, like our code | Test only | 120, each in two scripts |

Requests to a voice assistant, translated from English and adapted to India, with **60 intents** and 55 kinds of slot. We use
the official split: 11,514 sentences for training, 2,033 for our choices (dev) and 2,974 for the test. The counts match the
paper.

**Very uneven.** `calendar_set` has 810 training sentences, `cooking_query` has 4. The 10 rarest:

| Intent | Training | Dev | Test |
|---|---|---|---|
| `cooking_query` | 4 | 2 | **0** |
| `music_dislikeness` | 14 | 2 | 4 |
| `audio_volume_other` | 18 | 0 | 6 |
| `iot_hue_lighton` | 22 | 5 | 3 |
| `general_greet` | 25 | 2 | 1 |
| `iot_wemo_on` | 48 | 7 | 10 |
| `music_settings` | 51 | 8 | 6 |
| `audio_volume_down` | 52 | 8 | 11 |
| `datetime_convert` | 52 | 9 | 15 |
| `iot_wemo_off` | 52 | 5 | 18 |

All 60 are in [`data/intent_counts.csv`](data/intent_counts.csv). Because `cooking_query` has no test sentence, macro-F1 on the
Hindi test is the average of 59 intents.

**What we noticed:**

- **Nearly only Devanagari, but not quite.** 949 training sentences (8%) have a word in Latin letters, mostly the name of the
  assistant, "olly". 15 have no Devanagari at all, and a few of those are romanised Hindi, such as "gaana".
- **133 test sentences (4%) also stand word for word in the training,** because people often say the same short thing. We keep
  the official split and also give the scores without them.
- **Some labels are wrong.** "बत्तियां बंद" (lights off) is labelled `iot_hue_lighton`. With 22 examples, that hurts.
- **Numbers are written as words** ("नौ बजे"), never as digits. Our Hinglish sentences have digits, as people type them.

**Our Hinglish test:** two sentences for each intent, such as "kal subah 6 baje alarm laga do", and each one again in
Devanagari. Nobody trained on them or chose anything with them. More in [tests/README.md](tests/README.md).

## Run it

From this folder, with the virtual environment active:

```powershell
pip install -e .. -r requirements.txt
pytest                             # fast tests, no weights or data needed
python -m src.data                 # how often each intent occurs. Downloads MASSIVE, about 1 MB
python -m http.server -d app 8000  # the demo at http://localhost:8000
```

Everything trains on a laptop GPU with 4 GB: the GRU in about a minute, MuRIL in 14, the slots in 6.

The demo is only the static page in [`app/`](app). The models run in the visitor's browser, so the text is never uploaded. To publish a
new version, follow [CONTRIBUTING.md](../CONTRIBUTING.md#publishing) for the weights, then:

```powershell
python -m src.export_onnx          # both models for the browser
hf upload ai-journey-india/bhasha-bodh-gru outputs/bhasha-bodh-gru .
hf upload ai-journey-india/bhasha-bodh-muril outputs/bhasha-bodh-muril .
hf upload ai-journey-india/bhasha-bodh app . --repo-type space
```

Set the version tag *after* all uploads, and then in `VERSION` at the top of `app/app.js` and in `src/weights.py`. To roll back, set those
two to the last good tag.

## Teach-back

Each of us explains the part the **other** person built, in our own words and without notes. If it
doesn't make sense yet, we go through the code together and write it again.

### Raj explains MuRIL and the transformer

> **Draft: rewrite in your own words.** Raj still has to do this without notes.

My GRU reads a sentence like someone who sees one word at a time through a small hole and has to remember the rest.
MuRIL puts the whole sentence on the table. Every word looks at every other word and decides whom to listen to.

That is attention. In "बत्ती बंद कर दो", the word "बंद" asks: what is being switched off? "बत्ती" answers best, so "बंद"
takes in a lot of "बत्ती" and hardly anything of "दो". In "आवाज़ बंद कर दो" the same word listens to "आवाज़" and becomes
something else. In my word2vec, "बंद" is one point on the map, whatever stands next to it. MuRIL does this in twelve
rounds, and in every round twelve times side by side, so that different heads can look for different things.

It doesn't work with whole words but with pieces. My list has only the words from our training, and everything else is
"unknown" to it. MuRIL cuts a rare word into parts that it knows. In front it puts an extra piece, `[CLS]`, that means
nothing at first. It listens to all the others for twelve rounds, and in the end it holds a summary of the sentence.
Bhavesh reads only that and turns it into 60 scores.

The real trick is that it didn't start with our 11,514 sentences. Google let it guess hidden words in huge amounts of
text from 17 languages, part of it in Latin letters. So it knew Hindi before it met our data, and it had also seen
"subah" and "baje". Bhavesh then trained it a little further on our intents, in small steps, so that it doesn't forget
what it knows. The word vectors themselves stayed frozen, or it wouldn't have fitted on our graphics card.

It isn't free. MuRIL has 238 million weights, mine has half a million.

### Bhavesh explains embeddings and the GRU

> **Draft: rewrite in your own words.** Bhavesh still has to do this without notes.

A computer can't read "सोमवार". The simplest way out is to give every word its own box and count what is in the boxes.
That is TF-IDF, and it works surprisingly well. But the box for "सोमवार" is as far from "मंगलवार" as from "पिज़्ज़ा". What
the model learns about Monday doesn't help it with Tuesday.

An embedding is a map instead of boxes. Every word is a place, with 100 numbers instead of two. Raj built the map with a
guessing game: here is a word, which of these eleven stood next to it? Weekdays stand next to the same words, so they end
up in the same corner. Nobody wrote down what a weekday is. You know a word by the company it keeps.

A sentence is several points on that map. If you just take the middle of them, you get mush, and that did worse than
counting. The GRU walks from word to word instead and carries a notebook with 128 numbers. At every word two gates decide:
how much of the old page do I keep, and how much do I write new? At "को" it hardly changes anything. At "अलार्म" it writes
a lot. So it can hold on to something important until the end of the sentence, which a simple RNN would have forgotten.

Raj sends two of them through the sentence, one from each side, because in Hindi the verb comes last: whether I should set
the alarm or delete it only shows at the end. From all the pages he keeps the largest value of each number, and one last
layer turns that into 60 scores.

Its weak spot is the list of words. It knows 3,160 of them, nearly all in Devanagari. "subah" isn't on it, and then the
GRU sees the same grey dot for every word.
