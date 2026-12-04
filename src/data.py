"""Download, cache, and prepare the MNIST handwritten-digit dataset.

MNIST is 70,000 grayscale 28x28 images of digits 0-9:
60,000 official training images and 10,000 official test images.
This module also carves a validation split out of the training set.

The files are the original IDX format, fetched from a well-known public
mirror and then cached locally as ``data/mnist.npz`` so later runs are instant.
"""

from __future__ import annotations

import gzip
import struct
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Google's hosted copy of the original Yann LeCun MNIST files, then the
# mirror PyTorch uses if the first one fails.
MIRRORS = [
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
]

FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}

USER_AGENT = "numpy-mnist-from-scratch/1.0 (educational)"


@dataclass
class MNISTData:
    """Prepared MNIST arrays, ready to feed a neural net."""

    x_train: np.ndarray  # (n_train, 784) float32 in [0, 1]
    y_train: np.ndarray  # (n_train, 10)  one-hot float32
    y_train_labels: np.ndarray  # (n_train,) uint8
    x_val: np.ndarray
    y_val: np.ndarray
    y_val_labels: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    y_test_labels: np.ndarray

    @property
    def n_train(self) -> int:
        return int(self.x_train.shape[0])

    @property
    def n_val(self) -> int:
        return int(self.x_val.shape[0])

    @property
    def n_test(self) -> int:
        return int(self.x_test.shape[0])


def default_data_dir() -> Path:
    """``data/`` at the repository root, regardless of the working directory."""
    return Path(__file__).resolve().parents[1] / "data"


def _download(filename: str, dest: Path, timeout: int = 60) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    last_error: Exception | None = None
    for base in MIRRORS:
        url = base + filename
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=timeout) as response:
                dest.write_bytes(response.read())
            if dest.stat().st_size < 1000:
                raise OSError(f"Downloaded file looks too small: {dest}")
            return
        except Exception as exc:  # try the next mirror
            last_error = exc
            if dest.exists():
                dest.unlink()
    raise RuntimeError(
        f"Could not download {filename} from any mirror. Last error: {last_error}"
    )


def _read_idx_images(path: Path) -> np.ndarray:
    """Parse a gzipped IDX image file into an array of shape (N, 28, 28)."""
    with gzip.open(path, "rb") as fh:
        magic, n_images, rows, cols = struct.unpack(">IIII", fh.read(16))
        if magic != 2051:
            raise ValueError(f"Bad image magic number {magic} in {path}")
        data = np.frombuffer(fh.read(), dtype=np.uint8)
        return data.reshape(n_images, rows, cols)


def _read_idx_labels(path: Path) -> np.ndarray:
    """Parse a gzipped IDX label file into an array of shape (N,)."""
    with gzip.open(path, "rb") as fh:
        magic, n_labels = struct.unpack(">II", fh.read(8))
        if magic != 2049:
            raise ValueError(f"Bad label magic number {magic} in {path}")
        return np.frombuffer(fh.read(), dtype=np.uint8).copy()


def download_mnist(data_dir: Path | None = None) -> Path:
    """Download the four MNIST files if needed and cache them as ``mnist.npz``.

    Returns the path to the cached ``.npz`` file.
    """
    data_dir = Path(data_dir) if data_dir is not None else default_data_dir()
    data_dir.mkdir(parents=True, exist_ok=True)
    cache_path = data_dir / "mnist.npz"
    if cache_path.exists():
        return cache_path

    raw_dir = data_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for key, filename in FILES.items():
        dest = raw_dir / filename
        if not dest.exists():
            print(f"Downloading {filename} ...")
            _download(filename, dest)
        paths[key] = dest

    x_train = _read_idx_images(paths["train_images"])
    y_train = _read_idx_labels(paths["train_labels"])
    x_test = _read_idx_images(paths["test_images"])
    y_test = _read_idx_labels(paths["test_labels"])
    np.savez_compressed(
        cache_path,
        x_train=x_train,
        y_train=y_train,
        x_test=x_test,
        y_test=y_test,
    )
    print(f"Cached MNIST at {cache_path}")
    return cache_path


def one_hot(labels: np.ndarray, n_classes: int = 10) -> np.ndarray:
    """Convert integer labels of shape (N,) to a one-hot matrix of shape (N, C)."""
    labels = np.asarray(labels, dtype=np.int64)
    out = np.zeros((labels.shape[0], n_classes), dtype=np.float32)
    out[np.arange(labels.shape[0]), labels] = 1.0
    return out


def train_val_split(
    x: np.ndarray,
    y_labels: np.ndarray,
    val_size: int = 10_000,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Shuffle and split the official training set into train and validation."""
    if val_size <= 0 or val_size >= x.shape[0]:
        raise ValueError(f"val_size must be between 1 and {x.shape[0] - 1}")
    rng = np.random.default_rng(seed)
    indices = rng.permutation(x.shape[0])
    val_idx, train_idx = indices[:val_size], indices[val_size:]
    return x[train_idx], y_labels[train_idx], x[val_idx], y_labels[val_idx]


def prepare_images(images: np.ndarray) -> np.ndarray:
    """Flatten 28x28 images and scale pixels from 0-255 to 0-1 float32."""
    images = np.asarray(images)
    flat = images.reshape(images.shape[0], -1).astype(np.float32)
    return flat / 255.0


def load_mnist(
    data_dir: Path | None = None,
    val_size: int = 10_000,
    seed: int = 42,
) -> MNISTData:
    """Download (if needed), normalise, one-hot encode, and split MNIST."""
    cache_path = download_mnist(data_dir)
    with np.load(cache_path) as arrays:
        x_all = arrays["x_train"]
        y_all = arrays["y_train"]
        x_test_img = arrays["x_test"]
        y_test_labels = arrays["y_test"]

    x_tr_img, y_tr_labels, x_va_img, y_va_labels = train_val_split(
        x_all, y_all, val_size=val_size, seed=seed
    )
    return MNISTData(
        x_train=prepare_images(x_tr_img),
        y_train=one_hot(y_tr_labels),
        y_train_labels=y_tr_labels.astype(np.uint8),
        x_val=prepare_images(x_va_img),
        y_val=one_hot(y_va_labels),
        y_val_labels=y_va_labels.astype(np.uint8),
        x_test=prepare_images(x_test_img),
        y_test=one_hot(y_test_labels),
        y_test_labels=y_test_labels.astype(np.uint8),
    )


def plot_samples(
    images: np.ndarray,
    labels: np.ndarray,
    path: Path,
    n: int = 16,
    title: str = "MNIST samples",
) -> Path:
    """Save a small grid of digit images so you can check the data looks right."""
    import matplotlib.pyplot as plt

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = min(n, images.shape[0])
    cols = 8
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.2, rows * 1.4))
    axes = np.atleast_1d(axes).ravel()
    for i, ax in enumerate(axes):
        ax.axis("off")
        if i >= n:
            continue
        img = images[i]
        if img.ndim == 1:
            img = img.reshape(28, 28)
        ax.imshow(img, cmap="gray")
        ax.set_title(str(int(labels[i])), fontsize=9)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return path


if __name__ == "__main__":
    data = load_mnist()
    print(
        f"train {data.x_train.shape}  val {data.x_val.shape}  "
        f"test {data.x_test.shape}"
    )
    print(f"pixel range: {data.x_train.min():.3f} .. {data.x_train.max():.3f}")
    out = Path(__file__).resolve().parents[1] / "outputs" / "mnist_samples.png"
    plot_samples(data.x_train, data.y_train_labels, out)
    print(f"wrote {out}")
