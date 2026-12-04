"""Step 7: the wired-up network: shapes, predict, save/load."""

from __future__ import annotations

import numpy as np

from src.data import one_hot
from src.model import NeuralNet
from src.optim import SGD


def test_forward_shapes_and_predict():
    rng = np.random.default_rng(0)
    model = NeuralNet([8, 5, 3], rng=0)
    x = rng.normal(size=(4, 8))
    logits = model.forward(x)
    assert isinstance(logits, np.ndarray)
    assert logits.shape == (4, 3)
    preds = model.predict(x)
    assert preds.shape == (4,)
    assert set(preds.tolist()).issubset({0, 1, 2})


def test_forward_with_labels_returns_a_finite_scalar_loss():
    rng = np.random.default_rng(1)
    model = NeuralNet([8, 5, 3], rng=1)
    x = rng.normal(size=(4, 8))
    labels = np.array([0, 1, 2, 1])
    loss = model.forward(x, one_hot(labels, n_classes=3).astype(np.float64))
    assert np.isscalar(loss) or np.asarray(loss).shape == ()
    assert np.isfinite(float(loss))
    assert float(loss) >= 0.0


def test_save_and_load_roundtrip(tmp_path):
    model = NeuralNet([6, 4, 2], rng=2)
    path = tmp_path / "model.npz"
    model.save(path)
    clone = NeuralNet([6, 4, 2], rng=99)
    clone.load(path)
    x = np.random.default_rng(0).normal(size=(3, 6))
    np.testing.assert_allclose(clone.forward(x), model.forward(x))


def test_one_sgd_step_decreases_loss():
    rng = np.random.default_rng(0)
    model = NeuralNet([8, 8, 3], rng=0)
    x = rng.normal(size=(16, 8))
    labels = rng.integers(0, 3, size=16)
    y = one_hot(labels, n_classes=3).astype(np.float64)
    opt = SGD(model, lr=0.2, momentum=0.0)
    loss_before = float(model.forward(x, y))
    model.backward()
    opt.step()
    loss_after = float(model.forward(x, y))
    assert loss_after < loss_before, (loss_before, loss_after)
