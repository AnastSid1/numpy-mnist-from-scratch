"""A small feed-forward network made of Dense, ReLU, and SoftmaxCrossEntropy.

This file is already written. It just wires the layers you implement in
``layers.py``. Once those pass their tests, this model should work.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.layers import Dense, ReLU, SoftmaxCrossEntropy


class NeuralNet:
    """Fully connected classifier.

    Parameters
    ----------
    layer_sizes :
        Width of each layer, including the input. ``[784, 128, 10]`` means
        one hidden layer of 128 ReLU units and a 10-class output.
    rng :
        Optional seed or NumPy Generator, passed to every Dense layer.
    """

    def __init__(
        self,
        layer_sizes: list[int] | tuple[int, ...],
        rng: np.random.Generator | int | None = None,
    ) -> None:
        if len(layer_sizes) < 2:
            raise ValueError("layer_sizes needs at least input and output, e.g. [784, 10]")
        if not isinstance(rng, np.random.Generator):
            rng = np.random.default_rng(rng)

        self.layer_sizes = list(layer_sizes)
        self.layers: list[Dense | ReLU] = []
        for i in range(len(layer_sizes) - 1):
            self.layers.append(Dense(layer_sizes[i], layer_sizes[i + 1], rng=rng))
            # ReLU between hidden layers only — the last Dense feeds the loss.
            if i < len(layer_sizes) - 2:
                self.layers.append(ReLU())
        self.loss_layer = SoftmaxCrossEntropy()
        self.logits: np.ndarray | None = None
        self.loss: float | None = None

    def forward(self, x: np.ndarray, y: np.ndarray | None = None) -> np.ndarray | float:
        """Run the network.

        If ``y`` is None, returns the logits (shape ``(batch, n_classes)``).
        If ``y`` is a one-hot label matrix, returns the mean cross-entropy loss.
        """
        out = x
        for layer in self.layers:
            out = layer.forward(out)
        self.logits = out
        if y is None:
            return out
        self.loss = self.loss_layer.forward(out, y)
        return self.loss

    def backward(self) -> np.ndarray:
        """Backprop through the loss and every layer. Returns dL/dx."""
        if self.loss is None:
            raise RuntimeError("Call forward(x, y) before backward().")
        dout = self.loss_layer.backward()
        for layer in reversed(self.layers):
            dout = layer.backward(dout)
        return dout

    def dense_layers(self) -> list[Dense]:
        return [layer for layer in self.layers if isinstance(layer, Dense)]

    def params_and_grads(self) -> list[tuple[np.ndarray, np.ndarray]]:
        """Pairs of ``(parameter, gradient)`` for the optimizer."""
        pairs: list[tuple[np.ndarray, np.ndarray]] = []
        for layer in self.dense_layers():
            pairs.append((layer.W, layer.dW))
            pairs.append((layer.b, layer.db))
        return pairs

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Return predicted class indices of shape (batch_size,)."""
        logits = self.forward(x)
        return np.argmax(logits, axis=1)

    def accuracy(self, x: np.ndarray, labels: np.ndarray) -> float:
        """Fraction of correct predictions. ``labels`` are integer class ids."""
        preds = self.predict(x)
        return float(np.mean(preds == labels))

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"layer_sizes": np.array(self.layer_sizes)}
        for i, layer in enumerate(self.dense_layers()):
            payload[f"W{i}"] = layer.W
            payload[f"b{i}"] = layer.b
        np.savez(path, **payload)

    def load(self, path: str | Path) -> None:
        with np.load(path, allow_pickle=False) as arrays:
            saved_sizes = arrays["layer_sizes"].tolist()
            if saved_sizes != self.layer_sizes:
                raise ValueError(
                    f"Saved architecture {saved_sizes} does not match {self.layer_sizes}"
                )
            for i, layer in enumerate(self.dense_layers()):
                layer.W = arrays[f"W{i}"]
                layer.b = arrays[f"b{i}"]
