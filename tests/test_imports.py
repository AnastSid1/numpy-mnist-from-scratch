"""The starter repo must import cleanly before any math is implemented."""

from __future__ import annotations


def test_public_modules_import():
    from src import data, evaluate, layers, model, optim, train, utils  # noqa: F401

    assert hasattr(layers, "Dense")
    assert hasattr(layers, "ReLU")
    assert hasattr(layers, "SoftmaxCrossEntropy")
    assert hasattr(model, "NeuralNet")
    assert hasattr(optim, "SGD")
    assert callable(utils.check_dense_gradients)
