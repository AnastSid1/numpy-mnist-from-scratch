"""Helpers: numerical gradient checking, and a stable softmax for plots.

Gradient checking is how you know your backward pass is actually right.
The idea is simple: the derivative is the slope, so you can approximate
``dL/dθ`` by poking θ a tiny bit up and down and measuring how L changes:

    numerical_grad ≈ (L(θ + ε) - L(θ - ε)) / (2ε)

If that stays close to the gradient your ``backward`` computed, you are good.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def stable_softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable softmax along the last axis. Used for plots only."""
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=-1, keepdims=True)


def relative_error(analytic: np.ndarray, numeric: np.ndarray, eps: float = 1e-8) -> float:
    """A scale-free measure of how far two gradient arrays are from each other."""
    a = np.asarray(analytic, dtype=np.float64)
    n = np.asarray(numeric, dtype=np.float64)
    return float(np.max(np.abs(a - n) / (np.maximum(np.abs(a), np.abs(n)) + eps)))


def numerical_gradient(
    f: Callable[[], float],
    x: np.ndarray,
    eps: float = 1e-5,
) -> np.ndarray:
    """Central-difference gradient of scalar ``f()`` with respect to array ``x``.

    ``f`` should read the *current* contents of ``x`` (the same object).
    This function temporarily writes to ``x`` and restores every entry.
    """
    grad = np.zeros_like(x, dtype=np.float64)
    original = np.array(x, dtype=np.float64, copy=True)
    it = np.nditer(original, flags=["multi_index"])
    while not it.finished:
        idx = it.multi_index
        x[idx] = original[idx] + eps
        plus = float(f())
        x[idx] = original[idx] - eps
        minus = float(f())
        x[idx] = original[idx]
        grad[idx] = (plus - minus) / (2.0 * eps)
        it.iternext()
    np.copyto(x, original)
    return grad


def check_dense_gradients(
    n_in: int = 4,
    n_out: int = 3,
    batch: int = 5,
    seed: int = 0,
    eps: float = 1e-5,
) -> dict[str, float]:
    """Compare analytic vs numerical gradients for one Dense layer.

    The dummy loss is ``L = sum(y)``, so ``dL/dy`` is all ones. That is
    enough to test ``Dense.backward`` in isolation.

    Returns a dict of relative errors for ``W``, ``b``, and ``x``.
    Values around ``1e-8`` to ``1e-6`` mean the backward pass is correct.
    Anything above ``1e-5`` is a red flag.
    """
    from src.layers import Dense

    rng = np.random.default_rng(seed)
    layer = Dense(n_in, n_out, rng=rng)
    x = rng.normal(size=(batch, n_in)).astype(np.float64)

    y = layer.forward(x)
    dx = layer.backward(np.ones_like(y))
    dW, db = layer.dW.copy(), layer.db.copy()

    def loss() -> float:
        return float(layer.forward(x).sum())

    return {
        "W": relative_error(dW, numerical_gradient(loss, layer.W, eps=eps)),
        "b": relative_error(db, numerical_gradient(loss, layer.b, eps=eps)),
        "x": relative_error(dx, numerical_gradient(loss, x, eps=eps)),
    }


def check_relu_gradients(
    shape: tuple[int, ...] = (5, 4),
    seed: int = 0,
    eps: float = 1e-5,
) -> float:
    """Relative error of ReLU's analytic gradient vs a numerical one.

    Inputs are nudged away from 0 so the kink at the origin does not
    confuse the finite-difference check.
    """
    from src.layers import ReLU

    rng = np.random.default_rng(seed)
    x = rng.normal(size=shape).astype(np.float64)
    x[np.abs(x) < 0.1] = 0.1  # stay away from the non-differentiable point
    layer = ReLU()
    y = layer.forward(x)
    dx = layer.backward(np.ones_like(y))

    def loss() -> float:
        return float(layer.forward(x).sum())

    return relative_error(dx, numerical_gradient(loss, x, eps=eps))


def check_softmax_ce_gradients(
    batch: int = 5,
    n_classes: int = 4,
    seed: int = 0,
    eps: float = 1e-5,
) -> float:
    """Relative error of the fused softmax-cross-entropy gradient vs numerical."""
    from src.layers import SoftmaxCrossEntropy

    rng = np.random.default_rng(seed)
    logits = rng.normal(size=(batch, n_classes)).astype(np.float64)
    labels = rng.integers(0, n_classes, size=batch)
    y = np.zeros((batch, n_classes), dtype=np.float64)
    y[np.arange(batch), labels] = 1.0

    layer = SoftmaxCrossEntropy()
    layer.forward(logits, y)
    dlogits = layer.backward()

    def loss() -> float:
        return float(layer.forward(logits, y))

    return relative_error(dlogits, numerical_gradient(loss, logits, eps=eps))


def check_model_gradients(
    layer_sizes: tuple[int, ...] = (6, 5, 3),
    batch: int = 4,
    seed: int = 0,
    eps: float = 1e-5,
) -> dict[str, float]:
    """End-to-end numerical check of every Dense parameter in a small net."""
    from src.model import NeuralNet

    rng = np.random.default_rng(seed)
    model = NeuralNet(list(layer_sizes), rng=rng)
    x = rng.normal(size=(batch, layer_sizes[0])).astype(np.float64)
    labels = rng.integers(0, layer_sizes[-1], size=batch)
    y = np.zeros((batch, layer_sizes[-1]), dtype=np.float64)
    y[np.arange(batch), labels] = 1.0

    model.forward(x, y)
    model.backward()
    analytic = [(param.copy(), grad.copy()) for param, grad in model.params_and_grads()]

    errors: dict[str, float] = {}
    for i, (param, grad) in enumerate(analytic):
        # params_and_grads returns live views; use those for numerical_gradient
        live_param, _live_grad = model.params_and_grads()[i]

        def loss(p=live_param) -> float:  # noqa: ARG001 — binds the live array
            return float(model.forward(x, y))

        errors[f"param_{i}"] = relative_error(
            grad, numerical_gradient(loss, live_param, eps=eps)
        )
    return errors
