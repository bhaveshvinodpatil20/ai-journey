# 08 · Dabbawala DQN: learning a delivery round

Learns a good lunchbox delivery round, inspired by Mumbai's dabbawalas.

**Status:** not started · **Demo:** TODO · **Model:** TODO

**Baseline and demo app:** Bhavesh · **Challenger, evaluation and README:** Raj

## Baseline vs Challenger

| | Baseline | Challenger |
|---|---|---|
| **Owner** | Bhavesh | Raj |
| **Idea** | three steps: a nearest-stop rule, then a genetic algorithm for the stop order, then tabular Q-learning | a Double DQN |
| **Also does** | demo app | evaluation and this README |
| **Notebook** | [baseline.ipynb](notebooks/baseline.ipynb) | [challenger.ipynb](notebooks/challenger.ipynb) |

Both models meet in one shared notebook, [evaluation.ipynb](notebooks/evaluation.ipynb): same test
split, same metric, same machine.

**Stretch goal**, only once everything else is done: several workers who share one area, as a multi-agent problem (lesson 23).

Lessons behind it: 21 Genetic algorithms · 22 Deep reinforcement learning.

## Data

None to download: write a small Gymnasium environment and generate the stops.

| Dataset | Licence | Used for | Rows used |
|---|---|---|---|
| Our own simulator | Ours (MIT) | Training and test | TODO |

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
| Quality (mean extra distance compared with the shortest possible round) | TODO | TODO |
| CPU latency, p95 | TODO | TODO |
| Size | TODO | TODO |

**Which one ships, and why:** TODO

## Teach-back

Each of us explains the part the **other** person built, in our own words and without notes. If it
doesn't make sense yet, we go through the code together and write it again.

- **Raj explains the baseline:** TODO
- **Bhavesh explains the challenger:** TODO
- **What surprised us:** TODO
