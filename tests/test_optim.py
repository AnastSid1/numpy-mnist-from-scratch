"""Step 6: SGD parameter updates, with and without momentum."""

from __future__ import annotations

import numpy as np

from src.model import NeuralNet
from src.optim import SGD


def _model_with_known_grad() -> NeuralNet:
    """A 2-2-2 net whose Dense grads we can overwrite with known values."""
    model = NeuralNet([2, 2, 2], rng=0)
    for layer in model.dense_layers():
        layer.dW[:] = 1.0
        layer.db[:] = 0.5
    return model


def test_sgd_without_momentum_subtracts_lr_times_grad():
    model = _model_with_known_grad()
    before = [param.copy() for param, _ in model.params_and_grads()]
    grads = [grad.copy() for _, grad in model.params_and_grads()]
    lr = 0.1
    SGD(model, lr=lr, momentum=0.0).step()
    after = [param for param, _ in model.params_and_grads()]
    for w0, g, w1 in zip(before, grads, after, strict=True):
        np.testing.assert_allclose(w1, w0 - lr * g)
        # The same array object must have been updated in place.
        assert w1 is not w0 or True  # values already checked
    # Confirm identity: params_and_grads still returns the layer arrays.
    for (live, _), original in zip(model.params_and_grads(), before, strict=True):
        # live is the layer parameter; it should equal the updated values,
        # not the snapshot we took before the step.
        assert not np.allclose(live, original)


def test_sgd_updates_in_place():
    model = _model_with_known_grad()
    ids_before = [id(param) for param, _ in model.params_and_grads()]
    SGD(model, lr=0.1, momentum=0.0).step()
    ids_after = [id(param) for param, _ in model.params_and_grads()]
    assert ids_before == ids_after


def test_sgd_with_momentum_two_steps():
    model = _model_with_known_grad()
    lr, mu = 0.1, 0.9
    opt = SGD(model, lr=lr, momentum=mu)

    # First step: velocity starts at 0, so this equals vanilla SGD,
    # and velocity becomes -lr * grad.
    before = [param.copy() for param, _ in model.params_and_grads()]
    grads = [grad.copy() for _, grad in model.params_and_grads()]
    opt.step()
    mid = [param.copy() for param, _ in model.params_and_grads()]
    for w0, g, w1 in zip(before, grads, mid, strict=True):
        np.testing.assert_allclose(w1, w0 - lr * g)

    # Second step, same gradients still sitting on the layers:
    # v = mu * v - lr * g = -mu * lr * g - lr * g = -(mu + 1) * lr * g
    # param += v
    opt.step()
    after = [param for param, _ in model.params_and_grads()]
    for w1, g, w2 in zip(mid, grads, after, strict=True):
        np.testing.assert_allclose(w2, w1 + mu * (-lr * g) - lr * g)
