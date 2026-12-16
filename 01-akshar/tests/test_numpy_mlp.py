"""The hand-written network is correct: gradients, learning, saving."""

import numpy as np

from src.numpy_mlp import MLP, SGD, cross_entropy, gradient_check, softmax


def toy(n=24, inputs=12, classes=4):
    rng = np.random.default_rng(0)
    y = rng.integers(classes, size=n)
    x = rng.normal(size=(n, inputs)) + 2 * np.eye(classes, inputs)[y]
    return x, y


def test_softmax_is_a_probability_and_does_not_overflow():
    probs = softmax(np.array([[1000.0, 999.0], [0.0, 0.0]]))
    np.testing.assert_allclose(probs.sum(axis=1), 1)
    np.testing.assert_allclose(probs[1], 0.5)


def test_untrained_loss_is_that_of_a_blind_guess():
    np.testing.assert_allclose(cross_entropy(np.full((5, 46), 1 / 46), np.arange(5)), np.log(46))


def test_gradients_match_numerical_ones():
    x, y = toy()
    result = gradient_check(MLP(12, 8, 4, dtype=np.float64), x, y)
    assert set(result) == {"W1", "b1", "W2", "b2"}
    for name, r in result.items():
        assert r["gap"] < 1e-5, (name, r)
        assert r["checked"] > r["skipped"], (name, r)


def test_gradient_check_catches_a_wrong_gradient():
    class Broken(MLP):
        def backward(self, cache, y):
            grads = super().backward(cache, y)
            return grads | {"W1": grads["W1"] * 1.01}  # only 1% off

    x, y = toy()
    result = gradient_check(Broken(12, 8, 4, dtype=np.float64), x, y)
    assert result["W1"]["gap"] > 1e-3
    assert result["W2"]["gap"] < 1e-5


def test_sgd_learns_a_toy_problem():
    x, y = toy(n=200)
    model = MLP(12, 16, 4)
    optimizer = SGD(model.params, lr=0.1)
    before = model.loss(x, y)
    for _ in range(200):
        optimizer.step(model.backward(model.forward(x)[1], y))
    assert model.loss(x, y) < before / 5
    assert (model.predict_proba(x).argmax(1) == y).mean() > 0.95


def test_save_and_load_give_the_same_answers(tmp_path):
    x, _ = toy()
    model = MLP(12, 8, 4)
    model.save(tmp_path / "m.safetensors", labels=list("abcd"))
    again = MLP.load(tmp_path / "m.safetensors")
    np.testing.assert_array_equal(again.predict_proba(x), model.predict_proba(x))
