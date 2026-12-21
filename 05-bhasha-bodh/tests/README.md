# Tests

`pytest` runs the fast tests. They need no weights and no dataset.

## `hinglish_test.csv`: written by us

120 requests to a voice assistant, **written by us** for this project and not taken from any dataset: two for each of the 60
MASSIVE intents. Every row holds the same sentence twice, in **Latin letters** (`hinglish`) and in **Devanagari**
(`devanagari`), so that we can tell what the script alone costs.

It is a robustness test, never training data. Nothing was trained or tuned on it. The labels follow how MASSIVE uses its
intents, and no sentence is a copy of a MASSIVE one. It is small, so a difference of a few points means little. People also
spell romanised Hindi in many more ways than these.

Licence: MIT, like our code. The names of the intents come from MASSIVE (CC BY 4.0).
