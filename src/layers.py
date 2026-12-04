"""Building blocks of the network: Dense, ReLU, and Softmax + cross-entropy.

The class structure, weight initialisation, and docstrings are already here.
Your job is to fill in the methods marked ``TODO`` — that is the actual math.
Each ``TODO`` raises ``NotImplementedError`` until you replace it.
"""

from __future__ import annotations

import numpy as np


class Dense:
    """Fully connected layer: ``y = x @ W + b``.

    Parameters
    ----------
    n_in, n_out :
        Input and output sizes.
    rng :
        Optional ``np.random.Generator`` (or an integer seed) so tests can
        be made reproducible.
    """

    def __init__(
        self,
        n_in: int,
        n_out: int,
        rng: np.random.Generator | int | None = None,
    ) -> None:
        if n_in < 1 or n_out < 1:
            raise ValueError("n_in and n_out must be positive")
        if not isinstance(rng, np.random.Generator):
            rng = np.random.default_rng(rng)
        # He initialisation works well with ReLU: variance 2 / n_in.
        self.W = rng.normal(0.0, np.sqrt(2.0 / n_in), size=(n_in, n_out)).astype(
            np.float64
        )
        self.b = np.zeros(n_out, dtype=np.float64)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        self.x: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Compute the linear transform ``y = x @ W + b``.

        Parameters
        ----------
        x : array of shape (batch_size, n_in)
            Incoming activations (or flattened pixels for the first layer).

        Returns
        -------
        y : array of shape (batch_size, n_out)

        Hints
        -----
        - Store ``x`` on ``self.x`` so ``backward`` can use it later.
        - ``@`` is matrix multiply. ``self.b`` has shape ``(n_out,)`` and
          broadcasts across the batch (it is added to every row).
        - Do not apply ReLU or softmax here. This layer is only the linear bit.
        """
        # TODO: cache x, then return x @ W + b
        raise NotImplementedError("Dense.forward")

    def backward(self, dout: np.ndarray) -> np.ndarray:
        """Backprop through the linear transform.

        Parameters
        ----------
        dout : array of shape (batch_size, n_out)
            Gradient of the loss with respect to this layer's output.

        Returns
        -------
        dx : array of shape (batch_size, n_in)
            Gradient of the loss with respect to this layer's input.

        Side effects
        ------------
        Must write:
        - ``self.dW`` with shape ``(n_in, n_out)``
        - ``self.db`` with shape ``(n_out,)``

        Hints
        -----
        If ``y = x @ W + b`` and ``dout`` is ``dL/dy``:

        - ``dL/dW = x.T @ dout``
        - ``dL/db = dout.sum(axis=0)``   (sum over the batch)
        - ``dL/dx = dout @ W.T``

        ``self.x`` is the cache from ``forward``. Call ``forward`` first.
        """
        # TODO: set self.dW and self.db, return dx
        raise NotImplementedError("Dense.backward")


class ReLU:
    """Rectified Linear Unit: ``y = max(0, x)``.

    No learnable parameters. The only thing to cache is which entries were
    positive, so backward can pass the gradient through those and block the rest.
    """

    def __init__(self) -> None:
        self.mask: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Apply ReLU element-wise.

        Parameters
        ----------
        x : array of any shape

        Returns
        -------
        y : array of the same shape, with negatives zeroed out

        Hints
        -----
        - ``np.maximum(0, x)`` does the forward pass.
        - Cache a boolean mask ``self.mask = (x > 0)`` for backward.
          At exactly 0 the derivative is undefined; treating 0 as "off"
          (mask False) is the usual choice.
        """
        # TODO: cache a mask of positive entries and return max(0, x)
        raise NotImplementedError("ReLU.forward")

    def backward(self, dout: np.ndarray) -> np.ndarray:
        """Backprop through ReLU.

        Parameters
        ----------
        dout : array, same shape as the input of ``forward``
            Gradient of the loss with respect to this layer's output.

        Returns
        -------
        dx : array, same shape
            ``dout`` where the original input was positive, otherwise 0.

        Hints
        -----
        ``dx = dout * self.mask``  (True/False becomes 1/0).
        """
        # TODO: return dout where the mask is True, else 0
        raise NotImplementedError("ReLU.backward")


class SoftmaxCrossEntropy:
    """Softmax + mean cross-entropy, fused as one layer for a clean gradient.

    Why fuse them? The softmax Jacobian is messy on its own, but when you
    combine softmax with cross-entropy the gradient collapses to something
    almost too simple: ``probs - y_onehot``, averaged over the batch.

    ``forward`` returns the *mean* loss over the batch (a Python float).
    ``backward`` must therefore also divide by the batch size.
    """

    def __init__(self) -> None:
        self.probs: np.ndarray | None = None
        self.y: np.ndarray | None = None

    def forward(self, logits: np.ndarray, y_onehot: np.ndarray) -> float:
        """Softmax the logits, then mean cross-entropy against the labels.

        Parameters
        ----------
        logits : array of shape (batch_size, n_classes)
            Raw scores from the last Dense layer (not probabilities yet).
        y_onehot : array of shape (batch_size, n_classes)
            One-hot labels, each row a single 1 and the rest 0s.

        Returns
        -------
        loss : float
            ``mean_over_batch( -sum(y * log(probs)) )``.

        Hints
        -----
        1. For numerical stability, subtract the per-row max *before* ``exp``::

               shifted = logits - logits.max(axis=1, keepdims=True)
               exp = np.exp(shifted)
               probs = exp / exp.sum(axis=1, keepdims=True)

        2. Cache ``self.probs`` and ``self.y`` for backward.
        3. Use ``np.log(probs + 1e-12)`` so ``log(0)`` can never happen.
        4. Loss is the *mean* over the batch, not the sum.
        """
        # TODO: stable softmax, cache probs and y, return mean cross-entropy
        raise NotImplementedError("SoftmaxCrossEntropy.forward")

    def backward(self) -> np.ndarray:
        """Gradient of the mean cross-entropy with respect to the logits.

        Returns
        -------
        dlogits : array of shape (batch_size, n_classes)

        Hints
        -----
        If the loss is the mean over the batch::

            dlogits = (self.probs - self.y) / batch_size

        No extra input is needed — everything was cached in ``forward``.
        """
        # TODO: return (probs - y) / batch_size
        raise NotImplementedError("SoftmaxCrossEntropy.backward")
