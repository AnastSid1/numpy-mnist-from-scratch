"""Mini-batch training loop, logging, and history plots.

This file is already written. It will work as soon as the layer and SGD
stubs in ``layers.py`` and ``optim.py`` are filled in.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from src.data import load_mnist
from src.evaluate import evaluate, plot_history
from src.model import NeuralNet
from src.optim import SGD


def default_output_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "outputs"


def iterate_minibatches(
    x: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    rng: np.random.Generator,
    shuffle: bool = True,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield ``(x_batch, y_batch)`` covering the dataset once."""
    n = x.shape[0]
    indices = rng.permutation(n) if shuffle else np.arange(n)
    for start in range(0, n, batch_size):
        sl = indices[start : start + batch_size]
        yield x[sl], y[sl]


def epoch_metrics(
    model: NeuralNet,
    x: np.ndarray,
    y_onehot: np.ndarray,
    labels: np.ndarray,
    batch_size: int = 1024,
) -> tuple[float, float]:
    """Mean loss and accuracy over a full split, computed in batches to save RAM."""
    total_loss = 0.0
    total_correct = 0
    n = x.shape[0]
    for start in range(0, n, batch_size):
        xb = x[start : start + batch_size]
        yb = y_onehot[start : start + batch_size]
        lb = labels[start : start + batch_size]
        total_loss += float(model.forward(xb, yb)) * xb.shape[0]
        total_correct += int(np.sum(model.predict(xb) == lb))
    return total_loss / n, total_correct / n


def train(
    model: NeuralNet,
    optimizer: SGD,
    x_train: np.ndarray,
    y_train: np.ndarray,
    y_train_labels: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    y_val_labels: np.ndarray,
    epochs: int = 8,
    batch_size: int = 64,
    seed: int = 0,
    output_dir: Path | None = None,
    log_every: int = 1,
) -> dict[str, list[float]]:
    """Run mini-batch SGD and write loss/accuracy history under ``outputs/``."""
    output_dir = Path(output_dir) if output_dir is not None else default_output_dir()
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    history: dict[str, list[float]] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }

    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        running = 0.0
        n_seen = 0
        for xb, yb in iterate_minibatches(x_train, y_train, batch_size, rng, shuffle=True):
            loss = float(model.forward(xb, yb))
            model.backward()
            optimizer.step()
            running += loss * xb.shape[0]
            n_seen += xb.shape[0]
        _ = running / max(n_seen, 1)  # kept as a sanity check of the loop

        train_loss, train_acc = epoch_metrics(model, x_train, y_train, y_train_labels)
        val_loss, val_acc = epoch_metrics(model, x_val, y_val, y_val_labels)
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        elapsed = time.perf_counter() - t0

        if epoch % log_every == 0 or epoch == 1 or epoch == epochs:
            print(
                f"epoch {epoch:3d}/{epochs}  "
                f"train loss {train_loss:.4f} acc {train_acc * 100:5.2f}%  "
                f"val loss {val_loss:.4f} acc {val_acc * 100:5.2f}%  "
                f"({elapsed:.1f}s)"
            )

    history_path = output_dir / "history.json"
    history_path.write_text(json.dumps(history, indent=2))
    plot_history(history, output_dir / "history.png")
    model.save(output_dir / "model.npz")
    print(f"wrote {history_path}")
    print(f"wrote {output_dir / 'history.png'}")
    print(f"wrote {output_dir / 'model.npz'}")
    return history


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a NumPy neural net on MNIST")
    parser.add_argument("--hidden", type=int, default=128, help="hidden layer width")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="defaults to <repo>/outputs",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    output_dir = args.output_dir or default_output_dir()
    print("Loading MNIST ...")
    data = load_mnist()
    print(
        f"train {data.x_train.shape}  val {data.x_val.shape}  "
        f"test {data.x_test.shape}"
    )

    sizes = [data.x_train.shape[1], args.hidden, 10]
    print(
        f"model {sizes}  lr={args.lr}  momentum={args.momentum}  "
        f"batch={args.batch_size}  epochs={args.epochs}"
    )
    model = NeuralNet(sizes, rng=args.seed)
    optimizer = SGD(model, lr=args.lr, momentum=args.momentum)

    t0 = time.perf_counter()
    train(
        model,
        optimizer,
        data.x_train,
        data.y_train,
        data.y_train_labels,
        data.x_val,
        data.y_val,
        data.y_val_labels,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
        output_dir=output_dir,
    )
    elapsed = time.perf_counter() - t0
    print(f"training wall time: {elapsed:.1f}s")

    print("Evaluating on the official test set ...")
    results = evaluate(
        model,
        data.x_test,
        data.y_test,
        data.y_test_labels,
        output_dir=output_dir,
        prefix="test",
    )
    summary = {
        "architecture": sizes,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "momentum": args.momentum,
        "seed": args.seed,
        "test_accuracy": results["accuracy"],
        "test_loss": results["loss"],
        "training_seconds": elapsed,
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"wrote {summary_path}")


if __name__ == "__main__":
    main()
