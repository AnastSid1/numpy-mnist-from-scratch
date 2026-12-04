# MNIST Neural Network from Scratch (NumPy)

A two-layer neural network trained on the MNIST handwritten-digit dataset, written in NumPy only — no PyTorch, no TensorFlow. Every forward and backward pass is implemented by hand.

This is a portfolio project and a learning project. Data loading, the training loop, plots, and tests were already in the scaffold. The math — Dense, ReLU, softmax + cross-entropy, and SGD — is implemented by hand in `src/layers.py` and `src/optim.py`. [`PLAN.md`](PLAN.md) is the step-by-step path that led here.

## Results

- **Architecture:** 784 → 128 ReLU → 10 (softmax)
- **Optimizer:** SGD, learning rate `0.1`, momentum `0.9`, batch size 64
- **Training:** 8 epochs, about 19 seconds
- **Validation accuracy:** 97.1%
- **Test accuracy:** 97.6%

I built the derivatives myself and checked them against a numerical (finite-difference) gradient before training.

## Plots

**Training curves**

![Loss and accuracy over epochs](outputs/history.png)

**Confusion matrix on the official test set**

![Confusion matrix](outputs/test_confusion_matrix.png)

**A few digits the model still gets wrong** (true label → predicted label)

![Misclassified test images](outputs/test_misclassified.png)

## What I learned

- What backprop is actually doing, not just the name of the algorithm.

Backprop is the loss sending a message backward through the network. That message is the chain rule: each layer multiplies the upstream gradient by its own local derivative. Each layer receives "how much should your output change," turns that into "how much should your weights change," and passes a message to the layer before it. For the dense layer that is three multiplies: `dW = x.T @ dout`, `db = dout.sum(axis=0)`, and `dx = dout @ W.T`. ReLU only forwards the message where the input was positive. Everywhere else the input was turned into zero, so it had no effect on the loss and the gradient is zero. 

- Why softmax and cross-entropy are usually implemented as one layer.

Softmax and cross-entropy are one layer because the separate derivatives are messy, and together they collapse. Combining them is also more numerically stable: the fused gradient never divides by a tiny probability. Softmax turns the 10 logits into probabilities that add up to 1. Cross-entropy is `-log` of the probability on the true digit. The gradient of that pair is just `(predicted probabilities − one-hot label) / batch size`: push the scores toward the correct class. 

- Why you subtract the max logit before `exp` (numerical stability).

Before `exp`, each row subtracts its largest logit. `exp` of a large number overflows to `inf` and the loss becomes `nan`. Subtracting the max does not change the probabilities, because softmax only cares about differences between logits, and it keeps every exponent in a range the machine can represent.

- How a numerical gradient check tells you a backward pass is right.

The numerical gradient check confirms that those backward formulas are right. The test nudges one input by a tiny amount in both directions, measures how the loss actually moves, and compares that slope to the gradient from `backward`. It passes when the two gradients match to within a very small relative error (under `1e-6` in these tests). If they disagree, the formulas are wrong, even if training later looks like it is learning.

- What a confusion matrix shows that a single accuracy number hides.

A single accuracy number hides which mistakes are left. 97.6% on the test set still leaves a few hundred wrong digits. On this run the most common mix-up is a 4 predicted as a 9 (13 times). Next are 2s read as 8 or 7 (9 times each). 5 predicted as 3 happens 8 times, so 3 and 5 do get confused, but they are not the top pair. The misclassified grid shows that many of those images are messy handwriting a person would find hard to read. 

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
