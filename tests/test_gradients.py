"""Numerical gradient checks — the safety net for every backward pass."""

from __future__ import annotations

from src.utils import (
    check_dense_gradients,
    check_model_gradients,
    check_relu_gradients,
    check_softmax_ce_gradients,
)

# A correct backward pass should land well under 1e-6 with float64 + ε=1e-5.
TOL = 1e-6


def test_relu_matches_numerical_gradient():
    assert check_relu_gradients() < TOL


def test_dense_matches_numerical_gradient():
    errors = check_dense_gradients()
    for name, error in errors.items():
        assert error < TOL, f"{name}: {error}"


def test_softmax_ce_matches_numerical_gradient():
    assert check_softmax_ce_gradients() < TOL


def test_full_model_matches_numerical_gradient():
    errors = check_model_gradients()
    for name, error in errors.items():
        assert error < TOL, f"{name}: {error}"
