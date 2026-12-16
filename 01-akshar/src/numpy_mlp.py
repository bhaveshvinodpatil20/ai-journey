"""A two-layer neural network in plain NumPy: no PyTorch and no autograd.

    pixels (1024) -> linear -> ReLU (hidden) -> linear -> scores (46) -> softmax

`notebooks/01_mlp_from_scratch.ipynb` explains every step.
"""

import json
from collections.abc import Iterator

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

ARCH = "mlp-numpy"


def softmax(scores: np.ndarray) -> np.ndarray:
    """Turn each row of scores into probabilities that add up to 1."""
    scores = scores - scores.max(axis=1, keepdims=True)  # avoids overflow, changes nothing else
    exp = np.exp(scores)
    return exp / exp.sum(axis=1, keepdims=True)


def cross_entropy(probs: np.ndarray, y: np.ndarray) -> float:
    """Average surprise at the right answer: 0 when the model is sure and right."""
    return float(-np.log(probs[np.arange(len(y)), y] + 1e-12).mean())


class MLP:
    def __init__(self, inputs=1024, hidden=512, classes=46, seed=42, dtype=np.float32):
        rng = np.random.default_rng(seed)
        # He initialisation: keeps the size of the signal steady through a ReLU layer.
        self.params = {
            "W1": rng.normal(0, np.sqrt(2 / inputs), (inputs, hidden)).astype(dtype),
            "b1": np.zeros(hidden, dtype),
            "W2": rng.normal(0, np.sqrt(2 / hidden), (hidden, classes)).astype(dtype),
            "b2": np.zeros(classes, dtype),
        }

    @property
    def n_params(self) -> int:
        return sum(p.size for p in self.params.values())

    def forward(self, x: np.ndarray) -> tuple[np.ndarray, dict]:
        """Return the probabilities, and what `backward` needs to remember."""
        p = self.params
        x = x.reshape(len(x), -1)
        z1 = x @ p["W1"] + p["b1"]
        a1 = np.maximum(z1, 0)
        probs = softmax(a1 @ p["W2"] + p["b2"])
        return probs, {"x": x, "z1": z1, "a1": a1, "probs": probs}

    def backward(self, cache: dict, y: np.ndarray) -> dict[str, np.ndarray]:
        """The chain rule, from the loss back to every weight."""
        n = len(y)
        # Softmax and cross-entropy together have a very simple gradient: probability - truth.
        d2 = cache["probs"].copy()
        d2[np.arange(n), y] -= 1
        d2 /= n
        # Send the blame back through W2. ReLU passes it on only where it was switched on.
        d1 = (d2 @ self.params["W2"].T) * (cache["z1"] > 0)
        return {
            "W2": cache["a1"].T @ d2,
            "b2": d2.sum(axis=0),
            "W1": cache["x"].T @ d1,
            "b1": d1.sum(axis=0),
        }

    def loss(self, x: np.ndarray, y: np.ndarray) -> float:
        return cross_entropy(self.forward(x)[0], y)

    def predict_proba(self, x: np.ndarray, batch=2048) -> np.ndarray:
        return np.concatenate([self.forward(x[i : i + batch])[0] for i in range(0, len(x), batch)])

    def save(self, path, labels: list[str]) -> None:
        save_file(self.params, path, metadata={"arch": ARCH, "labels": json.dumps(labels)})

    @classmethod
    def load(cls, path) -> "MLP":
        model = cls.__new__(cls)
        with safe_open(path, framework="numpy") as f:
            model.params = {name: f.get_tensor(name) for name in f.keys()}
        return model


class SGD:
    """Stochastic gradient descent with momentum: steps build up speed in a steady direction."""

    def __init__(self, params: dict, lr: float, momentum=0.9, weight_decay=0.0):
        self.params, self.lr = params, lr
        self.momentum, self.weight_decay = momentum, weight_decay
        self.speed = {name: np.zeros_like(p) for name, p in params.items()}

    def step(self, grads: dict) -> None:
        for name, p in self.params.items():
            g = grads[name]
            if name.startswith("W"):
                g = g + self.weight_decay * p  # pulls weights towards 0, against overfitting
            self.speed[name] = self.momentum * self.speed[name] - self.lr * g
            p += self.speed[name]


def batches(n: int, size: int, rng: np.random.Generator) -> Iterator[np.ndarray]:
    """Shuffle 0..n-1 and cut it into mini-batches."""
    order = rng.permutation(n)
    for i in range(0, n, size):
        yield order[i : i + size]


def gradient_check(model: MLP, x, y, samples=30, eps=1e-5, seed=0) -> dict[str, dict]:
    """Compare our gradients with numerical ones. Returns {name: {"gap", "checked", "skipped"}}.

    Nudge one weight up and down, see how much the loss really changes, and compare that with what
    `backward` claims. "gap" is the largest relative difference. Use a float64 model: float32
    rounding is too coarse for this.

    ReLU has a corner at 0, where the slope is not defined. If a nudge pushes a hidden unit across
    that corner, the numerical answer means nothing, so that weight is skipped and counted.
    """
    rng = np.random.default_rng(seed)
    cache = model.forward(x)[1]
    grads = model.backward(cache, y)
    result = {}
    for name, p in model.params.items():

        def nudged(i, value, p=p):
            old, p[i] = p[i], value
            probs, moved = model.forward(x)
            p[i] = old
            return cross_entropy(probs, y), np.array_equal(moved["z1"] > 0, cache["z1"] > 0)

        gaps, skipped = [], 0
        # Leave out weights with (almost) no gradient, such as those of a pixel that is always
        # black: rounding errors would drown the comparison.
        used = np.argwhere(np.abs(grads[name]) > 1e-6)
        for i in map(tuple, rng.choice(used, min(samples, len(used)), replace=False)):
            up, up_ok = nudged(i, p[i] + eps)
            down, down_ok = nudged(i, p[i] - eps)
            if not (up_ok and down_ok):
                skipped += 1
                continue
            numerical = (up - down) / (2 * eps)
            gaps.append(abs(numerical - grads[name][i]) / (abs(numerical) + abs(grads[name][i])))
        result[name] = {"gap": float(max(gaps)), "checked": len(gaps), "skipped": skipped}
    return result
