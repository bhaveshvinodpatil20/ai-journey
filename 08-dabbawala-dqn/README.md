# 08 · Dabbawala DQN: learning a delivery round

> A dabbawala fetches 3 to 8 tiffins and brings them to their offices before lunch, through moving traffic jams and monsoon potholes. A network learns the order.

[![Live demo: Hugging Face Space](https://img.shields.io/badge/Live_demo-Hugging_Face_Space-2ea44f?logo=huggingface&logoColor=white)](https://huggingface.co/spaces/ai-journey-india/dabbawala-dqn)
[![Model: DQN](https://img.shields.io/badge/Model-DQN-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/ai-journey-india/dabbawala-dqn)
[![CI](https://github.com/bhaveshvinodpatil20/ai-journey/actions/workflows/ci.yml/badge.svg?event=pull_request)](https://github.com/bhaveshvinodpatil20/ai-journey/actions/workflows/ci.yml)
[![Code: MIT](https://img.shields.io/badge/Code-MIT-blue)](../LICENSE)
[![Weights: MIT](https://img.shields.io/badge/Weights-MIT-lightgrey)](#data-and-licence)

**▶ [Try the live demo](https://huggingface.co/spaces/ai-journey-india/dabbawala-dqn)** · version `v0.1.0`, published · part of [ai-journey](../README.md)

[![Dabbawala DQN: a delivery route on a 12 by 12 city grid with traffic jams, a railway line and bridges](screenshot.png)](https://huggingface.co/spaces/ai-journey-india/dabbawala-dqn)

*The live demo: a day played by the network. The city, the jams and the potholes are made up.*

## Highlights

- **0.6 ms per decision against 24 to 31 ms:** the network ties with a genetic algorithm that plans again at every stop, and thinks about 50 times faster.
- **0.4 to 1.4 minutes faster than a fixed plan** when the jams move, on the same 500 test days for every method.
- **It also shows where learning loses:** when traffic can be predicted, the genetic algorithm is 1.3 to 4.9 minutes faster.

> **The main lesson:** where you can calculate, calculate. When the traffic can be predicted, a genetic algorithm is 1.3 to 4.9
> minutes faster than our network. When the jams move, the network gets ahead, by 0.4 to 1.4 minutes. But a genetic algorithm that plans
> again at every stop is just as good. It only needs about 50 times as long to think, which is still just 30 ms.

**Part 1** is [Dabbawala Q](https://github.com/rajpatil1390/ml-journey/tree/main/08-reinforcement) in our ml-journey: one tiffin, jams
that never move, and a Q-table with 200 states. Here the table no longer fits, and that is why we need a network.

## How it works

```mermaid
flowchart LR
    S["State: position, tiffins,<br/>jams and their direction"] --> D["DQN<br/>one value per tiffin"]
    D --> A["Next tiffin<br/>to fetch or deliver"]
    A --> N["Navigator walks the fastest<br/>way in this minute's traffic"]
    N --> E["12 x 12 city<br/>moving jams, potholes"]
    E -->|"reward: minutes, +20 on time"| D
    E --> S
```

<details>
<summary><b>Two models, one evaluation: baseline against challenger</b></summary>

| | Baseline | Challenger |
|---|---|---|
| **Owner** | Bhavesh | Raj |
| **Idea** | three steps: a nearest-stop rule, then a genetic algorithm for the stop order, then tabular Q-learning | DQN and Double DQN |
| **Notebook** | [01_baselines.ipynb](notebooks/01_baselines.ipynb) | [02_dqn.ipynb](notebooks/02_dqn.ipynb), [04_two_dabbawalas.ipynb](notebooks/04_two_dabbawalas.ipynb) |

All agents meet in one shared notebook, [03_evaluation.ipynb](notebooks/03_evaluation.ipynb): same days, same metrics, same machine. The
Q-table isn't in it, because it can't play days with new addresses.

</details>

<details>
<summary><b>The city: rules, rewards, and why a Q-table isn't enough</b></summary>

A 12 x 12 grid. The Western Line cuts it in two, and only three bridges cross it. He starts at the station.

- **An action is a tiffin:** which one to take care of next, 0 to 7. If it still waits at home, he fetches it. If he carries it, he delivers
  it. He can carry all of them.
- **A navigator walks.** At every corner it takes the fastest way with the traffic of this minute. All agents share it, so they differ only
  in the order. We chose this on purpose: a dabbawala knows his streets, and a day has 6 to 16 decisions instead of a hundred.
- **Three jams of 3 x 3 cells move,** one cell every 3 minutes, mostly straight on. At the edge they turn round.
- **Slips:** on a street with potholes he slips with probability p.
- **Everything that chance decides is drawn before the day starts.** So the same seed gives every agent exactly the same day.

| What happens | Minutes | Reward (n tiffins that day) |
|---|---|---|
| Walk one cell | 1 | -1 x the share of tiffins not delivered yet |
| ... inside a traffic jam | 1 + 4 | the same for each minute |
| ... with potholes, and he slips (probability p) | + 5 | the same |
| Pick up a tiffin | 0 | 0 |
| Deliver a tiffin within 60 minutes | 0 | +20 / n |
| Deliver it later | 0 | -20 / n |
| Choose a tiffin that is already delivered | 1 | as one minute of walking |

Over a whole day this adds up to **minus the average delivery time, plus 20 if all are on time, minus 20 if all are late.** The genetic
algorithm uses the same sum as its fitness. The day ends with the last delivery, or is cut off after 300 minutes.

**Why a Q-table isn't enough.** A state is where he stands, what happened to each tiffin, the addresses and the jams. For 8 tiffins that is
up to 10⁴⁶ states. In [01_baselines.ipynb](notebooks/01_baselines.ipynb) the table is as good as the genetic algorithm with 3 tiffins, the same customers every
day and still jams. With 8 it is far behind the simplest rule. With new addresses it never meets a state twice, and is worth as much as
going to any stop.

</details>

## Results

**Who wins when.** The same days at p = 0.1 with three kinds of traffic. Average delivery in minutes, over 3, 5 and 8 tiffins:

| | Nearest stop | Genetic algorithm | GA, again at every stop | DQN |
|---|---|---|---|---|
| **No jams** | 34.2 | **32.2** | 32.4 | 35.6 |
| **Jams stand still,** and the planner knows them | 44.9 | **42.1** | 42.2 | 45.0 |
| **Jams move** (as in the tables above) | 45.0 | 44.9 | 44.1 | **43.8** |

- **The genetic algorithm wins when the traffic can be predicted.** Then the day goes as it calculated.
- **DQN wins against the plan when the jams move.** Day by day it is 0.4 to 1.4 minutes faster. In 3 of the 9 settings this could still be
  chance. Against the nearest stop it is ahead in all 9, by 0.8 to 1.7 minutes.
- **It is a tie with the GA that plans again at every stop,** in 8 of the 9 settings.
- **DQN and Double DQN are equally good.**
- The network only trained with moving jams. With still ones in its training it would probably do better in the first two rows. We
  didn't try.

**Time to think,** on one thread of a laptop CPU, with 3 to 8 tiffins:

| | Nearest stop | Genetic algorithm | GA, again at every stop | DQN |
|---|---|---|---|---|
| Per decision, average | 0.3 ms | 6 to 11 ms | 24 to 31 ms | 0.6 ms |
| The longest wait in a day | 0.3 ms | 68 to 92 ms, before he sets off | 28 to 39 ms | 0.7 ms |

<details>
<summary><b>All results: every fleet size and monsoon, tiffins on time, the worst day, and which one ships</b></summary>

Everyone on **the same 500 test days**, in [03_evaluation.ipynb](notebooks/03_evaluation.ipynb): the same addresses, jams and slips. p is
the probability of slipping on a street with potholes. DQN and Double DQN: mean of three training seeds ± standard deviation.

**Average delivery time, in minutes** (lower is better)

| Tiffins | Monsoon p | Any stop | Nearest stop | Genetic algorithm | GA, again at every stop | DQN | Double DQN |
|---|---|---|---|---|---|---|---|
| 3 | 0 | 47.9 | 33.3 | 33.4 | **32.3** | 32.4 ± 0.0 | **32.3 ± 0.3** |
| 3 | 0.1 | 49.4 | 34.4 | 34.9 | 33.7 | **33.6 ± 0.1** | **33.6 ± 0.1** |
| 3 | 0.3 | 51.9 | 36.3 | 36.9 | **35.5** | **35.5 ± 0.1** | 35.6 ± 0.2 |
| 5 | 0 | 76.3 | 43.6 | 42.5 | 42.3 | **42.0 ± 0.6** | **42.0 ± 0.2** |
| 5 | 0.1 | 78.7 | 45.0 | 44.6 | 43.8 | **43.6 ± 0.3** | 43.7 ± 0.2 |
| 5 | 0.3 | 83.2 | 47.9 | 47.0 | 46.9 | **46.5 ± 0.5** | 46.7 ± 0.2 |
| 8 | 0 | 116.7 | 53.7 | 52.7 | 52.9 | **52.0 ± 0.2** | 52.2 ± 0.2 |
| 8 | 0.1 | 120.7 | 55.5 | 55.2 | 54.7 | **54.3 ± 0.2** | 54.4 ± 0.3 |
| 8 | 0.3 | 127.6 | 59.7 | 59.0 | 59.0 | **58.7 ± 0.2** | **58.7 ± 0.1** |

**On time: tiffins delivered within 60 minutes, in %** (higher is better)

| Tiffins | Monsoon p | Any stop | Nearest stop | Genetic algorithm | GA, again at every stop | DQN | Double DQN |
|---|---|---|---|---|---|---|---|
| 3 | 0 | 72.5 | 93.9 | 94.0 | **95.0** | 94.4 ± 0.1 | 94.9 ± 0.1 |
| 3 | 0.1 | 70.1 | **92.8** | 92.4 | 92.5 | **92.8 ± 0.3** | **92.8 ± 0.3** |
| 3 | 0.3 | 65.7 | 89.1 | 87.6 | 90.5 | **90.6 ± 0.3** | 90.0 ± 0.7 |
| 5 | 0 | 33.1 | 78.0 | 79.6 | 81.0 | 81.1 ± 0.7 | **81.6 ± 0.8** |
| 5 | 0.1 | 31.2 | 75.0 | 75.7 | 78.1 | 77.9 ± 0.8 | **78.3 ± 0.6** |
| 5 | 0.3 | 29.0 | 69.6 | 72.1 | 73.2 | **73.4 ± 0.7** | 73.1 ± 0.5 |
| 8 | 0 | 15.4 | 59.7 | 62.4 | 64.5 | **65.2 ± 0.4** | 65.1 ± 0.2 |
| 8 | 0.1 | 14.5 | 57.7 | 59.1 | **62.4** | 61.9 ± 0.3 | 61.9 ± 0.2 |
| 8 | 0.3 | 13.4 | 51.6 | 54.1 | **56.9** | **56.9 ± 0.3** | 56.4 ± 0.3 |

**The worst day: when the last tiffin arrived, in minutes**

| Tiffins | Monsoon p | Nearest stop | Genetic algorithm | GA, again at every stop | DQN | Double DQN |
|---|---|---|---|---|---|---|
| 3 | 0 / 0.1 / 0.3 | 90 / 98 / 100 | 100 / 101 / 109 | 98 / 103 / 109 | 96 ± 12 / 99 ± 3 / 104 ± 5 | 94 ± 3 / 99 ± 0 / 107 ± 4 |
| 5 | 0 / 0.1 / 0.3 | 122 / 123 / 129 | 127 / 135 / 140 | 119 / 129 / 139 | 113 ± 5 / 123 ± 3 / 138 ± 6 | 118 ± 2 / 128 ± 10 / 136 ± 14 |
| 8 | 0 / 0.1 / 0.3 | 151 / 151 / 175 | 157 / 160 / 162 | 151 / 172 / 166 | 144 ± 8 / 158 ± 8 / 179 ± 11 | 151 ± 5 / 157 ± 9 / 166 ± 2 |

One day out of 500 is a matter of luck, so nobody wins this table. A network promises no better worst day.

**Which one ships, and why:** the page shows **DQN** next to the nearest stop and the genetic algorithm. On the page the jams move, and a
network of 210 kB answers at once. For a real job with 8 stops we would start with the **GA that plans again**: just as good, no
training, and much better on calm days.

</details>

## Limitations

- **A simulation, not a routing system.** The city, the jams and the potholes are made up.
- **The network only trained with moving jams,** and does worse on calm days (35.6 against 32.2 minutes).
- **A simple rule is close:** "go to the nearest stop" is never more than 1.7 minutes behind with moving jams.
- **For a real job with 8 stops we would start with the genetic algorithm that plans again:** just as good, and no training.
- **No limit on how many tiffins he can carry,** which a real round would have.

## Lessons learned

<details>
<summary><b>What we learned, and what we would do next</b></summary>

- **Seeing the traffic isn't knowing where it goes.** A new plan with a photo of the traffic helps less than we thought, because the jams have
  moved on when he gets there. The network sees the direction of each jam and has learned to use it: if we lie to it about the
  directions, it loses 0.4 to 1.4 minutes.
- **"Double" didn't help, and we can see why it couldn't.** It is a cure for promises that are too high. Our DQN's promises were right to
  within half a point: the days are short and the last reward is certain.
- **Validation days are lucky too.** Plain DQN beat Double DQN there by a full point, with three seeds each. On the test days nothing of that was
  left. And the network that we published, the best of six on validation, is an ordinary one on the test.
- **The seeds agree this time.** In part 1, one of three CartPole runs failed. Here all six runs end within about 2 points. Short days and choosing
  tiffins instead of steps make the learning calm.
- **In a genetic algorithm, population comes before mutation.** With 30 rounds, mutation is worth 25 points. With 300 it makes hardly any
  difference. We had expected it to matter always.
- **A good encoding saves the repair shop.** Every tiffin is in the order twice, and the first one is the pick-up. So every child is a valid round.
- **A simple rule is a hard opponent.** The nearest stop is never more than 1.7 minutes behind DQN with moving jams.

**Stretch goal: two dabbawalas** ([04_two_dabbawalas.ipynb](notebooks/04_two_dabbawalas.ipynb)). At p = 0.1, reward of a day, higher is better:

| | 5 tiffins | 8 tiffins |
|---|---|---|
| Split into west and east, nearest stop | -13.0 | -22.4 |
| **Split into west and east, DQN trained alone** | -11.8 ± 0.0 | **-20.5 ± 0.0** |
| Free choice, DQN trained alone | -11.9 ± 0.1 | -21.2 ± 0.2 |
| Free choice, independent DQN trained as a pair | **-11.7 ± 0.6** | -22.0 ± 0.1 |

The simple split is as good or better. With 8 tiffins, practising together even made the network worse. Each one is only paid for his own tiffins, and doesn't
see where the other one is.

**What we would do next:** train with calm days too. Let the network suggest a few good rounds and the genetic algorithm finish them. Limit
how many tiffins he can carry. And show the two dabbawalas where the other one is.

</details>

## Data and licence

None to download. [`src/env.py`](src/env.py) is a [Gymnasium](https://gymnasium.farama.org/) environment, and every day comes from a seed.

| Days | Licence | Used for | How many |
|---|---|---|---|
| Our own simulator | Ours (MIT) | Training | 57,600 for each network |
| | | Validation: our choices and the learning curves | 540 |
| | | Test | 500 for each setting |

The code is under the [MIT License](../LICENSE). The published weights are under MIT.

## Run locally

From this folder, with the virtual environment active:

```powershell
pip install -e .. -r requirements.txt
pytest                             # fast tests, no weights needed
python -m http.server -d app 8000  # the demo at http://localhost:8000
```

<details>
<summary><b>More on running it and publishing a new version</b></summary>

One network trains in 7 to 9 minutes on a laptop GPU, with three at the same time. The evaluation takes about 12 minutes, nearly all of it the
genetic algorithm.

```python
from src.env import DabbawalaEnv

env = DabbawalaEnv(tiffins=5, monsoon=0.1)
observation, info = env.reset(seed=3)
print(env.render())
print(info["action_mask"])  # the tiffins that still need him
```

The demo is only the static page in [`app/`](app). The city, the rule and the genetic algorithm are written again in JavaScript, and a test
checks that both versions play a day in exactly the same way. To publish a new version, follow
[CONTRIBUTING.md](../CONTRIBUTING.md#publishing), then:

```powershell
hf upload ai-journey-india/dabbawala-dqn outputs/dabbawala-dqn .
hf upload ai-journey-india/dabbawala-dqn MODEL_CARD.md README.md
hf upload ai-journey-india/dabbawala-dqn app . --repo-type space
```

Set the version tag *after* all uploads, and then in `VERSION` at the top of `app/app.js` and in `src/weights.py`. To roll back, set those
two to the last good tag.

</details>

## Project structure

```text
08-dabbawala-dqn/
├── app/                      # the public demo, a static page
├── notebooks/                # baseline, challenger and shared evaluation
├── src/                      # model code shared by the notebooks and the app
├── tests/                    # fast tests
├── MODEL_CARD.md             # model card on the Hub
├── README.md                 # this page
├── requirements.txt          # pinned dependencies
└── screenshot.png            # the picture above
```

## Team

| Part | Built by |
|---|---|
| Baselines and demo | [Bhavesh Patil](https://github.com/bhaveshvinodpatil20) |
| Challenger, evaluation and write-up | [Raj Patil](https://github.com/rajpatil1390) |

Built as a pair: one shared notebook compares both models, and every change is reviewed by the other person in a pull request. [How we work](../CONTRIBUTING.md).

## Credits

- **Environment:** our own, on [Gymnasium](https://gymnasium.farama.org/) by the Farama Foundation (MIT).
- **Inspiration:** Mumbai's dabbawalas, who work in teams, with trains, and are much better at it.
- **Curriculum:** Microsoft's [AI-For-Beginners](https://github.com/microsoft/AI-For-Beginners) (MIT). Lessons behind this project: 21 Genetic algorithms · 22 Deep reinforcement learning · 23 Multi-agent systems.
