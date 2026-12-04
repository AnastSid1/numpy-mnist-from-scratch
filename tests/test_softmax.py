"""Step 5: fused softmax + cross-entropy."""

from __future__ import annotations

import numpy as np

from src.layers import SoftmaxCrossEntropy
from src.utils import check_softmax_ce_gradients, stable_softmax


def test_softmax_ce_forward_probabilities_and_loss():
    layer = SoftmaxCrossEntropy()
    logits = np.array(
        [
            [2.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    y = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    loss = layer.forward(logits, y)

    assert layer.probs is not None
    assert layer.probs.shape == (2, 3)
    np.testing.assert_allclose(layer.probs.sum(axis=1), 1.0)
    np.testing.assert_allclose(layer.probs, stable_softmax(logits))
    # Hand-computed mean cross-entropy: -mean(log p_true).
    expected = float(-np.log(layer.probs[0, 0]) - np.log(layer.probs[1, 1])) / 2.0
    np.testing.assert_allclose(loss, expected)


def test_softmax_ce_perfect_prediction_has_near_zero_loss():
    layer = SoftmaxCrossEntropy()
    logits = np.array([[20.0, 0.0, 0.0]], dtype=np.float64)
    y = np.array([[1.0, 0.0, 0.0]], dtype=np.float64)
    loss = layer.forward(logits, y)
    assert loss < 1e-6


def test_softmax_ce_backward_formula():
    layer = SoftmaxCrossEntropy()
    logits = np.array([[1.0, 2.0, 0.5], [0.0, -1.0, 3.0]], dtype=np.float64)
    y = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64)
    layer.forward(logits, y)
    dlogits = layer.backward()
    expected = (layer.probs - y) / 2.0
    np.testing.assert_allclose(dlogits, expected)
    # Gradients of a mean loss should sum to 0 across classes, per row,
    # because softmax probabilities and one-hot rows both sum to 1.
    np.testing.assert_allclose(dlogits.sum(axis=1), 0.0, atol=1e-12)


def test_softmax_ce_numerical_gradient():
    error = check_softmax_ce_gradients()
    assert error < 1e-6, f"Softmax-CE gradient relative error too high: {error}"


def test_softmax_ce_stable_with_large_logits():
    layer = SoftmaxCrossEntropy()
    logits = np.array([[1000.0, 1001.0, 999.0]], dtype=np.float64)
    y = np.array([[0.0, 1.0, 0.0]], dtype=np.float64)
    loss = layer.forward(logits, y)
    assert np.isfinite(loss)
    assert np.all(np.isfinite(layer.probs))
