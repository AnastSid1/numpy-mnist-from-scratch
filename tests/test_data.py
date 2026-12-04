"""Step 2: data loading and preparation. These tests pass on the starter repo."""

from __future__ import annotations

import numpy as np
import pytest

from src.data import load_mnist, one_hot, prepare_images, train_val_split


def test_one_hot_shape_and_values():
    labels = np.array([0, 3, 9, 3])
    encoded = one_hot(labels, n_classes=10)
    assert encoded.shape == (4, 10)
    assert encoded.dtype == np.float32
    assert np.array_equal(encoded.argmax(axis=1), labels)
    assert np.allclose(encoded.sum(axis=1), 1.0)
    assert encoded[1, 3] == 1.0
    assert encoded[1, 0] == 0.0


def test_prepare_images_flattens_and_scales():
    images = np.array([[[0, 255], [128, 64]]], dtype=np.uint8)  # (1, 2, 2)
    out = prepare_images(images)
    assert out.shape == (1, 4)
    assert out.dtype == np.float32
    assert np.allclose(out, np.array([[0.0, 1.0, 128 / 255, 64 / 255]], dtype=np.float32))


def test_train_val_split_sizes_and_disjoint():
    x = np.arange(20).reshape(10, 2)
    y = np.arange(10)
    x_tr, y_tr, x_va, y_va = train_val_split(x, y, val_size=3, seed=0)
    assert x_tr.shape[0] == 7 and x_va.shape[0] == 3
    assert y_tr.shape[0] == 7 and y_va.shape[0] == 3
    # Every original index appears exactly once.
    combined = np.sort(np.concatenate([y_tr, y_va]))
    assert np.array_equal(combined, y)
    # Same seed is reproducible; a different seed is not (almost surely).
    _, y_tr2, _, _ = train_val_split(x, y, val_size=3, seed=0)
    _, y_tr3, _, _ = train_val_split(x, y, val_size=3, seed=1)
    assert np.array_equal(y_tr, y_tr2)
    assert not np.array_equal(y_tr, y_tr3)


def test_train_val_split_rejects_bad_sizes():
    x = np.zeros((5, 2))
    y = np.zeros(5)
    with pytest.raises(ValueError):
        train_val_split(x, y, val_size=0)
    with pytest.raises(ValueError):
        train_val_split(x, y, val_size=5)


def test_load_mnist_shapes_and_ranges(tmp_path):
    # Reuse the repo cache if present; otherwise download into a temp dir.
    from src.data import default_data_dir

    repo_cache = default_data_dir() / "mnist.npz"
    data_dir = default_data_dir() if repo_cache.exists() else tmp_path

    data = load_mnist(data_dir=data_dir, val_size=10_000, seed=42)
    assert data.x_train.shape == (50_000, 784)
    assert data.x_val.shape == (10_000, 784)
    assert data.x_test.shape == (10_000, 784)
    assert data.y_train.shape == (50_000, 10)
    assert data.y_val.shape == (10_000, 10)
    assert data.y_test.shape == (10_000, 10)
    assert data.y_train_labels.shape == (50_000,)
    assert data.x_train.dtype == np.float32
    assert 0.0 <= float(data.x_train.min()) <= float(data.x_train.max()) <= 1.0
    assert 0.0 <= float(data.x_test.max()) <= 1.0
    assert set(data.y_train_labels.tolist()) == set(range(10))
    assert set(data.y_test_labels.tolist()) == set(range(10))
    # One-hot rows match the integer labels.
    assert np.array_equal(data.y_test.argmax(axis=1), data.y_test_labels)
