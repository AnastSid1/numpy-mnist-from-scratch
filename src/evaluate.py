"""Test-set accuracy, a confusion matrix, and plots of mistakes.

This file is already written. It uses the model you train in ``train.py``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.model import NeuralNet
from src.utils import stable_softmax


def default_output_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "outputs"


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = 10) -> np.ndarray:
    """Return an (n_classes, n_classes) matrix: rows are true, columns predicted."""
    matrix = np.zeros((n_classes, n_classes), dtype=np.int64)
    for truth, pred in zip(y_true.astype(int), y_pred.astype(int), strict=True):
        matrix[truth, pred] += 1
    return matrix


def plot_confusion_matrix(matrix: np.ndarray, path: Path, title: str = "Confusion matrix") -> Path:
    import matplotlib.pyplot as plt

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_xticks(range(matrix.shape[1]))
    ax.set_yticks(range(matrix.shape[0]))
    ax.set_title(title)
    thresh = matrix.max() / 2 if matrix.max() > 0 else 0
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(
                j,
                i,
                str(matrix[i, j]),
                ha="center",
                va="center",
                color="white" if matrix[i, j] > thresh else "black",
                fontsize=8,
            )
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_misclassified(
    images: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    path: Path,
    n: int = 16,
    probs: np.ndarray | None = None,
) -> Path:
    """Save a grid of images the model got wrong, with true → predicted labels."""
    import matplotlib.pyplot as plt

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    wrong = np.where(y_true != y_pred)[0]
    if wrong.size == 0:
        # Still write a tiny placeholder so the pipeline has an artefact.
        fig, ax = plt.subplots(figsize=(4, 2))
        ax.axis("off")
        ax.set_title("No misclassified examples")
        fig.savefig(path, dpi=120, bbox_inches="tight")
        plt.close(fig)
        return path

    pick = wrong[:n]
    cols = 4
    rows = int(np.ceil(len(pick) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.0, rows * 2.2))
    axes = np.atleast_1d(axes).ravel()
    for i, ax in enumerate(axes):
        ax.axis("off")
        if i >= len(pick):
            continue
        idx = pick[i]
        img = images[idx]
        if img.ndim == 1:
            img = img.reshape(28, 28)
        ax.imshow(img, cmap="gray")
        label = f"{int(y_true[idx])} → {int(y_pred[idx])}"
        if probs is not None:
            label += f"\n({probs[idx, y_pred[idx]]:.2f})"
        ax.set_title(label, fontsize=9, color="crimson")
    fig.suptitle("Misclassified test images (true → predicted)")
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_history(history: dict[str, list[float]], path: Path) -> Path:
    """Save training / validation loss and accuracy curves."""
    import matplotlib.pyplot as plt

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].plot(epochs, history["train_loss"], label="train")
    axes[0].plot(epochs, history["val_loss"], label="val")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, history["train_acc"], label="train")
    axes[1].plot(epochs, history["val_acc"], label="val")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title("Accuracy")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    axes[1].set_ylim(0, 1)

    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return path


def evaluate(
    model: NeuralNet,
    x: np.ndarray,
    y_onehot: np.ndarray,
    labels: np.ndarray,
    output_dir: Path | None = None,
    prefix: str = "test",
) -> dict[str, float | Path]:
    """Compute accuracy, write a confusion matrix and a misclassified grid."""
    output_dir = Path(output_dir) if output_dir is not None else default_output_dir()
    output_dir.mkdir(parents=True, exist_ok=True)

    logits = model.forward(x)
    preds = np.argmax(logits, axis=1)
    probs = stable_softmax(logits)
    acc = float(np.mean(preds == labels))
    loss = float(model.forward(x, y_onehot))
    matrix = confusion_matrix(labels, preds)

    cm_path = plot_confusion_matrix(
        matrix,
        output_dir / f"{prefix}_confusion_matrix.png",
        title=f"Confusion matrix ({prefix}, acc={acc:.3f})",
    )
    miss_path = plot_misclassified(
        x, labels, preds, output_dir / f"{prefix}_misclassified.png", probs=probs
    )
    np.save(output_dir / f"{prefix}_confusion_matrix.npy", matrix)

    print(f"{prefix} accuracy: {acc * 100:.2f}%   loss: {loss:.4f}")
    print(f"confusion matrix → {cm_path}")
    print(f"misclassified     → {miss_path}")
    return {
        "accuracy": acc,
        "loss": loss,
        "confusion_matrix": cm_path,
        "misclassified": miss_path,
    }
