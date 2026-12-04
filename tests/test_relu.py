"""Step 3: ReLU forward and backward."""

from __future__ import annotations

import numpy as np

from src.layers import ReLU
from src.utils import check_relu_gradients


def test_relu_forward_zeros_negatives_keeps_positives():
    layer = ReLU()
    x = np.array([[-2.0, 0.0, 3.5], [0.1, -0.1, 0.0]])
    y = layer.forward(x)
    assert y.shape == x.shape
    np.testing.assert_array_equal(y, np.array([[0.0, 0.0, 3.5], [0.1, 0.0, 0.0]]))
    # Input must not be modified in place.
    assert x[0, 0] == -2.0


def test_relu_backward_masks_gradient():
    layer = ReLU()
    x = np.array([[-2.0, 0.0, 3.5], [0.1, -0.1, 0.0]])
    layer.forward(x)
    dout = np.array([[10.0, 20.0, 30.0], [40.0, 50.0, 60.0]])
    dx = layer.backward(dout)
    np.testing.assert_array_equal(dx, np.array([[0.0, 0.0, 30.0], [40.0, 0.0, 0.0]]))


def test_relu_numerical_gradient():
    error = check_relu_gradients()
    assert error < 1e-6, f"ReLU gradient relative error too high: {error}"
