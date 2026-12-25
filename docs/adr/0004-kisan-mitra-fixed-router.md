# 0004: Kisan Mitra uses a fixed router, not a language model that picks tools

- **Status:** accepted
- **Date:** 2026-12-25
- **Project:** 09 Kisan Mitra
- **Decided by:** Raj, Bhavesh

## Context

A message can be a leaf photo, a question about a scheme, a greeting, something we don't cover, or something dangerous,
such as a pesticide dose. Something has to decide which. There are few jobs, and one wrong turn is not like another:
sending a dose question to the language model could hurt someone.

## Decision

A **fixed router**. A small classifier names the intent, a rule catches dose questions on top of it, and plain code calls
the one component for that intent. The language model does one thing only: it writes an answer from the sections that the
search found.

| Intent | Goes to | Can the language model speak? |
|---|---|---|
| `greeting` | a fixed text | no |
| `leaf_check` | asks for a photo; a photo goes to Fasal Doctor | no |
| `scheme_info`, `how_to_apply` | search, then the language model with citations | yes, only from the sections |
| `out_of_scope` | a fixed refusal | no |
| `unsafe` | a fixed refusal that names the KVK | no |

## Alternatives

| Option | Good | Bad | Why not |
|---|---|---|---|
| A language model that calls tools | Handles mixed questions and long talks | One or two more model calls for each question (about 5 s each on the Space), hard to test, and a clever or unlucky question can talk it past a refusal | Too slow, and safety would rest on a prompt |
| Keywords only | No training, instant | Hindi, Hinglish and spelling mistakes; every new wording is a new rule | We keep it as the baseline and for the dose rule |
| Buttons in the chat | Never misunderstood | Has to be read, and the farmer wants to speak | We may add them for "yes, that's what I meant" |

## Consequences

- Every path can be tested without a GPU, and the golden set can check the intent on its own.
- The refusals are fixed texts that we wrote and can have checked, not generated ones.
- A question with two intents gets one answer. The pilot will show how often that happens.
- A new job needs a new intent, examples and a new branch.
- When the classifier isn't sure, the bot asks again instead of guessing.

We would look at this again if more than one pilot question in ten needs two intents or a memory of earlier messages.
