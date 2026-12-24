---
title: Dabbawala DQN
colorFrom: yellow
colorTo: green
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: A dabbawala learns in which order to deliver tiffins
models:
  - ai-journey-india/dabbawala-dqn
---

A dabbawala has to fetch 3 to 8 tiffins at their homes and bring them to their offices before lunch, while traffic jams drive
through the city and the monsoon makes him slip. Choose who decides about the order, press **New day**, and watch the round:

- **Nearest stop:** a rule. Always go where he can be first.
- **Genetic:** a plan, evolved in the morning with the usual traffic.
- **DQN:** a small neural network that learned from thousands of simulated days,
  [dabbawala-dqn](https://huggingface.co/ai-journey-india/dabbawala-dqn), version `v0.1.0`.

All three play the same day, so the table under the map compares them fairly. But one day is mostly luck.

- **A simulation, not a route planner.** The city, the jams and the potholes are made up.
- **Runs on your device.** The page downloads the network once and does all the work in the browser. Nothing is uploaded.

Built by Raj and Bhavesh Patil as part of
[ai-journey](https://github.com/bhaveshvinodpatil20/ai-journey/tree/main/08-dabbawala-dqn).
