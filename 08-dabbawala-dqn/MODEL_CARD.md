---
license: mit
library_name: pytorch
pipeline_tag: reinforcement-learning
tags:
  - deep-reinforcement-learning
  - dqn
  - gymnasium
  - onnx
  - india
  - ai-journey
model-index:
  - name: dabbawala-dqn
    results:
      - task:
          type: reinforcement-learning
          name: Reinforcement learning
        dataset:
          name: "Simulated city, 500 test days, moving jams, monsoon 0.1, average over 3, 5 and 8 tiffins, mean of three training seeds"
          type: dabbawala-env
          split: test
        metrics:
          - type: "mean_delivery_minutes"
            value: 43.8
            name: "Average delivery time in minutes (lower is better)"
---

# Dabbawala DQN

Decides which tiffin a dabbawala should take care of next, in a small simulated Mumbai with traffic jams that move and a monsoon. It is the
challenger of [Dabbawala DQN](https://github.com/bhaveshvinodpatil20/ai-journey/tree/main/08-dabbawala-dqn), and you can watch it in the
[demo](https://huggingface.co/spaces/ai-journey-india/dabbawala-dqn).

> **A simulation, not a real routing system.** It only knows our made-up city of 12 x 12 cells. It can't plan a route on a real map, and real
> dabbawalas are much better at this.

## Model

| | |
|---|---|
| Version | `v0.1.0` |
| Built by | [Raj Patil](https://github.com/rajpatil1390) and [Bhavesh Patil](https://github.com/bhaveshvinodpatil20) |
| Architecture | Two small MLPs, shared by all tiffins. The first turns each tiffin into 96 numbers. The second sees them together with the mean and the maximum over all tiffins, and gives one value |
| Size | 50,689 parameters. `model.safetensors` 204 kB, `model.onnx` 210 kB |
| Input | `seen`: 89 numbers for each day. 17 about the day (his place, the clock, the rain, the tiffins left, the place and direction of three jams), then 9 for each of 8 tiffins |
| Output | `values`: 8 numbers, the expected reward for the rest of the day divided by 20. Take the highest one among the tiffins that still need him |

`model.*` is plain DQN, seed 0. The files `dqn_seed_*.safetensors` and `double_dqn_seed_*.safetensors` are all six networks of our comparison.

## Intended use

- **Made for:** learning how deep Q-learning works, and comparing it with a rule and a genetic algorithm.
- **Not for:** real deliveries, real maps, or judging how real people work.

## Training data

No dataset. The network played 57,600 days in
[our simulator](https://github.com/bhaveshvinodpatil20/ai-journey/blob/main/08-dabbawala-dqn/src/env.py) (MIT), with 3 to 8 tiffins, a
probability of slipping between 0 and 0.35, and new addresses and jams every day. The rewards of a day add up to minus the average delivery
time in minutes, plus 20 if all tiffins are on time (60 minutes), minus 20 if all are late.

## Training

Deep Q-learning with a replay buffer (400,000 decisions), a target network (renewed every 200 steps) and Huber loss. Epsilon falls from 1 to
0.05 in the first half. Adam with a learning rate from 1e-3 to 5e-5, batches of 1,024, 630,000 decisions, no discount. About 7 minutes on
an RTX 3050 Ti laptop GPU, while two others trained next to it.

We trained DQN and Double DQN with three seeds each, and published the one with the best reward on 540 validation days.

## Evaluation

500 test days for each line, the same for every agent. **This network,** and in brackets the mean ± standard deviation of the three DQN seeds:

| Tiffins | Monsoon p | Average delivery (min) | On time (%) | Nearest-stop rule (min) | Genetic algorithm (min) |
|---|---|---|---|---|---|
| 3 | 0 | 32.4 (32.4 ± 0.0) | 94.3 (94.4 ± 0.1) | 33.3 | 33.4 |
| 3 | 0.1 | 33.6 (33.6 ± 0.1) | 92.5 (92.8 ± 0.3) | 34.4 | 34.9 |
| 3 | 0.3 | 35.4 (35.5 ± 0.1) | 90.8 (90.6 ± 0.3) | 36.3 | 36.9 |
| 5 | 0 | 42.3 (42.0 ± 0.6) | 80.8 (81.1 ± 0.7) | 43.6 | 42.5 |
| 5 | 0.1 | 43.8 (43.6 ± 0.3) | 77.3 (77.9 ± 0.8) | 45.0 | 44.6 |
| 5 | 0.3 | 46.9 (46.5 ± 0.5) | 72.8 (73.4 ± 0.7) | 47.9 | 47.0 |
| 8 | 0 | 51.9 (52.0 ± 0.2) | 65.1 (65.2 ± 0.4) | 53.7 | 52.7 |
| 8 | 0.1 | 54.4 (54.3 ± 0.2) | 61.6 (61.9 ± 0.3) | 55.5 | 55.2 |
| 8 | 0.3 | 58.4 (58.7 ± 0.2) | 57.2 (56.9 ± 0.3) | 59.7 | 59.0 |

One decision takes 0.6 ms on one thread of a laptop CPU, and 0.3 ms in the browser. Most of that is working out the travel times that it sees.

Details are in
[the evaluation notebook](https://github.com/bhaveshvinodpatil20/ai-journey/blob/main/08-dabbawala-dqn/notebooks/03_evaluation.ipynb).

## Limits and bias

- **It is worse than planning when the traffic can be predicted.** Without jams, or with jams that stand still, the genetic algorithm is 1.3
  to 4.9 minutes faster. The network never saw such days in its training.
- **With moving jams the lead is small,** about a minute, and a genetic algorithm that plans again at every stop is just as good.
- **It has bad days.** With 5 tiffins it is slower than the genetic algorithm on 45% of the days, once by 25 minutes.
- **It only knows this city:** this grid, these three bridges, at most 8 tiffins, and a probability of slipping up to 0.35.
- **It has no idea of people.** He can carry any number of tiffins, never gets tired, and only one lunch time counts.

## How to use it

From a copy of [our repository](https://github.com/bhaveshvinodpatil20/ai-journey), in the `08-dabbawala-dqn` folder:

```python
from src.dqn import Agent
from src.env import make_days, play
from src.weights import load

days = make_days(100, tiffins=5, monsoon=0.1, seed=1)
simulator = play(days, Agent(load()))
print(simulator.delivered_at[:, :5].mean())
```
