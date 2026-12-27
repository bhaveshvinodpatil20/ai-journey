---
title: Sadak Suraksha
emoji: 🛣️
colorFrom: yellow
colorTo: red
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: Finds potholes and cracks in a road photo
models:
  - ai-journey-india/sadak-suraksha-ssdlite
  - ai-journey-india/sadak-suraksha-rtdetr
thumbnail: https://huggingface.co/spaces/ai-journey-india/README/resolve/main/assets/sadak-suraksha.png
---

Choose a road photo, and the page draws a box around every pothole and crack it finds, with names in English and Hindi. Set
how sure it has to be, see how many there are of each kind, and get a simple repair priority.

- **A demo, not an official road survey.** In our test on Indian roads the models found only about 1 in 5 cracks and
  potholes, and only about half of their boxes were right. If it finds nothing, that doesn't mean the road is fine.
- **The repair priority is our own simple rule,** not an engineering standard: 3 points for a pothole, 2 for alligator
  cracks, 1 for any other crack. It knows nothing about depth, traffic or the kind of road.
- **Runs on your device.** The page downloads a model once and does all the work in the browser. Your photo is never
  uploaded.
- **Two models, version `v0.1.0`:**
  [sadak-suraksha-ssdlite](https://huggingface.co/ai-journey-india/sadak-suraksha-ssdlite) is small and fast, and on
  Indian roads at least as good as the large one on average.
  [sadak-suraksha-rtdetr](https://huggingface.co/ai-journey-india/sadak-suraksha-rtdetr) is nine times larger and
  about five times slower. It is better at potholes, and far better in other countries.
- **Example photos and training data:** [RDD2022](https://doi.org/10.6084/m9.figshare.21431547) by Arya, Maeda, Ghosh,
  Toshniwal and Sekimoto (2022), CC BY-SA 4.0. The models keep that licence. Our own code is MIT.

Built by [Raj Patil](https://github.com/rajpatil1390) and [Bhavesh Patil](https://github.com/bhaveshvinodpatil20) as part of
[ai-journey](https://github.com/bhaveshvinodpatil20/ai-journey/tree/main/04-sadak-suraksha).
