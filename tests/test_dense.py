"""Step 4: Dense forward, backward, and a numerical gradient check."""

from __future__ import annotations

import numpy as np

from src.layers import Dense
from src.utils import check_dense_gradients


def test_dense_forward_known_values():
    layer = Dense(2, 3, rng=0)
    # Overwrite random weights with a known matrix so the test is exact.
    layer.W = np.array([[1.0, 0.0, -1.0], [0.5, 2.0, 1.0]])
    layer.b = np.array([0.1, -0.2, 0.3])
    x = np.array([[2.0, 0.0], [1.0, 1.0], [0.0, -1.0]])
    y = layer.forward(x)
    expected = x @ layer.W + layer.b
    np.testing.assert_allclose(y, expected)
    assert y.shape == (3, 3)
    # Cache needed by backward.
    np.testing.assert_array_equal(layer.x, x)


def test_dense_backward_known_values():
    layer = Dense(2, 3, rng=0)
    layer.W = np.array([[1.0, 0.0, -1.0], [0.5, 2.0, 1.0]], dtype=np.float64)
    layer.b = np.array([0.1, -0.2, 0.3], dtype=np.float64)
    x = np.array([[2.0, 0.0], [1.0, 1.0]], dtype=np.float64)
    layer.forward(x)
    dout = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 2.0]], dtype=np.float64)
    dx = layer.backward(dout)

    np.testing.assert_allclose(layer.dW, x.T @ dout)
    np.testing.assert_allclose(layer.db, dout.sum(axis=0))
    np.testing.assert_allclose(dx, dout @ layer.W.T)
    assert layer.dW.shape == layer.W.shape
    assert layer.db.shape == layer.b.shape
    assert dx.shape == x.shape


def test_dense_numerical_gradient():
    errors = check_dense_gradients()
    for name, error in errors.items():
        assert error < 1e-6, f"Dense {name} gradient relative error too high: {error}"
