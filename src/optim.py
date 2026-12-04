"""Optimizers. Start with vanilla SGD; momentum is a small extra if you want it."""

from __future__ import annotations

import numpy as np

from src.model import NeuralNet


class SGD:
    """Stochastic gradient descent, with optional momentum.

    Parameters
    ----------
    model :
        The network whose Dense parameters will be updated.
    lr :
        Learning rate (step size). Try ``0.1`` to start.
    momentum :
        If 0, this is plain SGD: ``param -= lr * grad``.
        If > 0 (0.9 is a common value), we keep a velocity and use::

            velocity = momentum * velocity - lr * grad
            param   += velocity

        That is the same update, plus a memory of previous steps that
        helps roll through shallow areas of the loss surface.
    """

    def __init__(self, model: NeuralNet, lr: float = 0.1, momentum: float = 0.0) -> None:
        if lr <= 0:
            raise ValueError("lr must be positive")
        if not 0 <= momentum < 1:
            raise ValueError("momentum must be in [0, 1)")
        self.model = model
        self.lr = lr
        self.momentum = momentum
        self.velocities: list[np.ndarray] = [
            np.zeros_like(param) for param, _grad in model.params_and_grads()
        ]

    def step(self) -> None:
        """Apply one update to every parameter, using the gradients already
        sitting on the layers (from the latest ``backward``).

        Hints
        -----
        Loop over ``self.model.params_and_grads()`` together with
        ``self.velocities``. For each ``(param, grad)`` pair:

        - If ``self.momentum == 0``:  ``param -= self.lr * grad``.
        - If ``self.momentum > 0``:
              ``velocity = momentum * velocity - lr * grad``
              ``param   += velocity``
          Write the new velocity back into ``self.velocities[i]``.

        Important: update the array *in place* (``param -= ...`` or
        ``param += ...``). Do not replace ``param`` with a new array, or
        the layer will keep pointing at the old one.
        """
        for i, (param, grad) in enumerate(self.model.params_and_grads()):
            if self.momentum == 0:
                param -= self.lr * grad
            else:
                velocity = self.momentum * self.velocities[i] - self.lr * grad
                self.velocities[i] = velocity
                param += velocity
