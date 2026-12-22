# Our questions

[`qa_eval.csv`](qa_eval.csv) holds **60 questions written by us**, Raj and Bhavesh, for the evaluation. Nobody tuned a model or
a prompt on them: we wrote them first and looked at the answers only in
[03_evaluation.ipynb](../notebooks/03_evaluation.ipynb).

| | Questions |
|---|---|
| In English | 40 |
| In Hindi | 15 |
| **Out of scope**, where the right answer is to refuse | 5 (4 in English, 1 in Hindi) |

Columns:

- `kind`: `direct` uses the words of the Constitution; `paraphrase` uses everyday words that are not in it, such as "Lok Sabha"
  or "budget"; `confusable` asks about an Article that people mix up with another one (the President's pardon and the Governor's,
  the three kinds of emergency, the retirement ages of the two courts); `amendment` needs the amendment notes under an Article.
- `gold`: the Article or Articles that answer the question, separated by `;`. Any of them counts as right. The Preamble is
  written `Preamble`.
- `expected`: a short answer in English, for the person who checks the answers by hand. It is not used for any score.

We checked every gold Article against the official text before using the questions. MIT, like our code.
