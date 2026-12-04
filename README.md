# MNIST Neural Network from Scratch (NumPy)

A two-layer neural network trained on the MNIST handwritten-digit dataset, written in NumPy only — no PyTorch, no TensorFlow. Every forward and backward pass is implemented by hand.

This is a portfolio project and a learning project. The repository starts as a scaffold: data loading, training loop, plots, and tests are already written. The core math (Dense, ReLU, softmax + cross-entropy, SGD) is left as stubs to be filled in. Follow [`PLAN.md`](PLAN.md) step by step.

## Results

<!-- Fill this in after you train. An example of the tone you want: -->

- **Architecture:** 784 → 128 ReLU → 10 (softmax)
- **Optimizer:** SGD, learning rate `0.1`, momentum `0.9`, batch size 64
- **Training:** _N_ epochs, about _T_ seconds on _your machine_
- **Validation accuracy:** _XX.X%_
- **Test accuracy:** _XX.X%_

I built the derivatives myself and checked them against a numerical (finite-difference) gradient before training.

## Plots

Drop the images from `outputs/` in here once you have them.

**Training curves**

![Loss and accuracy over epochs](outputs/history.png)

**Confusion matrix on the official test set**

![Confusion matrix](outputs/test_confusion_matrix.png)

**A few digits the model still gets wrong** (true label → predicted label)

![Misclassified test images](outputs/test_misclassified.png)

## What I learned

<!-- Write this in your own words after you finish. Prompts: -->

- What backprop is actually doing, not just the name of the algorithm.
- Why softmax and cross-entropy are usually implemented as one layer.
- Why you subtract the max logit before `exp` (numerical stability).
- How a numerical gradient check tells you a backward pass is right.
- What a confusion matrix shows that a single accuracy number hides.

## How to run

```bash
cd numpy-mnist-from-scratch
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

pytest -q
python -m src.data          # download MNIST and save a sample grid
python -m src.train         # train 784-128-10, then evaluate
```

Training writes everything under `outputs/`: `history.png`, `history.json`, `model.npz`, `summary.json`, `test_confusion_matrix.png`, and `test_misclassified.png`.

Useful flags:

```bash
python -m src.train --epochs 8 --hidden 128 --lr 0.1 --momentum 0.9 --batch-size 64
```

## Project layout

```
src/data.py       download, normalise, one-hot, train/val split
src/layers.py     Dense, ReLU, Softmax + cross-entropy
src/model.py      wires the layers together
src/optim.py      SGD (optional momentum)
src/train.py      mini-batch loop and logging
src/evaluate.py   test accuracy, confusion matrix, misclassified grid
src/utils.py      numerical gradient check
tests/            one test file per step in PLAN.md
```

## License

MIT. See [LICENSE](LICENSE).
