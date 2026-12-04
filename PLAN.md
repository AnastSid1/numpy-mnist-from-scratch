# Plan: a neural net from scratch, trained on MNIST

This is a Friday-afternoon / weekend project. You already know Python. The goal is to *write the math yourself* and end up with a small network that reads handwritten digits and scores roughly **97%** on the official MNIST test set.

The boring parts are already written: downloading the data, the training loop, the plots, and a test for every step. What you fill in are the four pieces that actually *are* the network:

1. ReLU
2. A Dense (fully connected) layer
3. Softmax + cross-entropy
4. An SGD parameter update

Do the steps in order. After each one, run the test it names. When that test is green, the piece is right — then move on. Don't start training until Step 7; a bug in an early layer will waste your time later.

---

## Setup (Mac)

Open Terminal, go to this folder, and create a virtual environment so the packages stay local to the project:

```bash
cd numpy-mnist-from-scratch
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest tests/test_imports.py tests/test_data.py -q -k 'not load_mnist'
```

The last command skips the one data test that needs a download, until Step 2. You should see the import test pass. A few other tests will fail with `NotImplementedError` — that is expected, those are the stubs you are about to fill in.

To deactivate the environment later: `deactivate`. Next time you come back, just `cd` into the folder and run `source .venv/bin/activate` again.

---

## Step 1 — Get comfortable with the repo

**Time:** about 15 minutes.

**What to do.** Read `README.md`, then skim (don't study) these files so you know where things live:

- `src/layers.py` — your stubs, with docstrings that already give the shapes and the formulas
- `src/model.py` — already written; it just lines the layers up
- `src/train.py` — already written; this is the loop that will call your code
- `tests/` — one file per step

**What "done" looks like.** You can explain, out loud, the path of one image: 784 pixels go into a Dense layer, then ReLU, then another Dense layer, then softmax, then a single loss number. You have not written any math yet.

**Test:** `pytest tests/test_imports.py -q`

---

## Step 2 — Load MNIST and look at it

**Time:** about 20 minutes, plus a short download the first time.

**What to do.** You don't have to write this part; `src/data.py` is finished. Run it, then read the arrays you get.

```bash
python -m src.data
pytest tests/test_data.py -q
```

That downloads the original MNIST files (from a public mirror), caches them as `data/mnist.npz`, and writes `outputs/mnist_samples.png`. Open that image. You should see real handwritten digits with their labels.

`load_mnist()` returns:

- `x_train` shape `(50000, 784)` — pixels scaled to `0..1`
- `y_train` shape `(50000, 10)` — one-hot labels (the digit 3 becomes `[0,0,0,1,0,0,0,0,0,0]`)
- a validation split of 10,000 images, carved out of the official 60,000 training images
- the official 10,000-image test set, which you must not use for training or for picking hyperparameters

**The math, in plain English.** A neural net wants numbers in a tight range, so we divide every pixel by 255. A one-hot label is just a way of saying "the correct class is this one" that works with the loss in Step 5. The validation set is a practice exam you can look at after every epoch; the test set is the final exam, taken once at the end.

**Test:** `pytest tests/test_data.py -q` — all of these should already pass.

---

## Step 3 — Implement ReLU

**Time:** about 20–30 minutes.

**What to build.** In `src/layers.py`, fill in `ReLU.forward` and `ReLU.backward`. Delete the `raise NotImplementedError` and write the real code. The docstring has the hint.

**The math, in plain English.** ReLU is a tiny filter: if a number is positive, leave it alone; if it is negative, turn it into 0. That is it. Why bother? A stack of Dense layers without something like ReLU in between is just one big linear function, which cannot learn "this curve is a 2, that one is a 5". ReLU adds a bend.

The backward pass is equally small. The loss tells each output "here is how much you should change." If that output came from a positive input, pass the message back unchanged. If it came from a negative input (which we had set to 0), the input had no effect on the loss, so the message is 0.

**Test:** `pytest tests/test_relu.py -q`

When this is green, ReLU is done. There is also a numerical gradient check in that file: the test pokes the input a tiny bit and checks that your backward pass agrees with the measured slope.

---

## Step 4 — Implement the Dense layer

**Time:** about 45–60 minutes. This is the most important step.

**What to build.** In `src/layers.py`, fill in `Dense.forward` and `Dense.backward`. Weights and biases are already created for you (He initialisation). You only write the math.

**The math, in plain English.** A Dense layer is a stack of linear scores, one per output neuron:

    y = x W + b

`x` is a batch of inputs, shape `(batch, n_in)`. `W` is a matrix of shape `(n_in, n_out)` — one column per output neuron, one row per input feature. `b` is a bias added to every row. Matrix multiply (`@` in Python) does all the neurons at once.

The backward pass answers three questions, given `dout` (how the loss wants `y` to change):

- How should `W` change?  `dW = x.T @ dout`
- How should `b` change?  `db = dout.sum(axis=0)` — the same bias is shared by every example, so we add up their votes
- How should the *input* change?  `dx = dout @ W.T` — we need this so the layer *before* this one can learn too

You do not have to derive these from scratch today, but you should be able to check the shapes. If a formula produces the wrong shape, it is the wrong formula.

Cache `x` in `forward`. `backward` needs the input that was actually used.

**Test:** `pytest tests/test_dense.py -q`

`test_dense_numerical_gradient` is the one that really matters. If it fails, your backward formulas are wrong, even if the network later "kind of" trains.

---

## Step 5 — Implement softmax + cross-entropy

**Time:** about 45–60 minutes.

**What to build.** In `src/layers.py`, fill in `SoftmaxCrossEntropy.forward` and `.backward`.

**The math, in plain English.** The last Dense layer spits out 10 raw scores, called *logits*. They can be any real numbers — 4.2, -1.1, 0.3 — and they do not add up to anything in particular. Softmax turns them into 10 probabilities that *do* add up to 1, and the biggest logit becomes the biggest probability.

Cross-entropy then asks: "how surprised were we by the correct label?" If the model gave the true digit a probability of 0.99, the loss is almost 0. If it gave it 0.01, the loss is large. The formula for one image is `-log(probability of the correct class)`. We average that over the batch.

Two practical details, both in the docstring:

- Subtract the max logit in each row *before* `exp`. Otherwise `exp(1000)` overflows and you get `nan`.
- We fuse softmax and cross-entropy into one layer because the gradient then collapses to something short:

      dlogits = (probs - y_onehot) / batch_size

  "Push the predicted probabilities toward the one-hot labels." That is the whole backward pass.

**Test:** `pytest tests/test_softmax.py -q`

There is a test with huge logits (`1000`, `1001`). If you forgot to subtract the max, it will blow up.

---

## Step 6 — Implement SGD

**Time:** about 20–30 minutes.

**What to build.** In `src/optim.py`, fill in `SGD.step`.

**The math, in plain English.** After a backward pass, every weight has a gradient sitting next to it: "if I nudge this weight up, the loss goes up by about this much." SGD nudges each weight in the *opposite* direction:

    param = param - learning_rate * grad

The learning rate is just the step size. Too big, and you jump over the useful region. Too small, and training crawls. `0.1` is a sensible start for this project.

Momentum (optional, but the default training command uses `0.9`) remembers the previous step and keeps rolling in that direction a little. It helps a lot in practice. The convention used here, and in the tests, is:

    velocity = momentum * velocity - learning_rate * grad
    param    = param + velocity

Update parameters *in place* (`param -= ...`). If you write `param = param - ...` you build a new array, and the layer will still be looking at the old one.

**Test:** `pytest tests/test_optim.py -q`

---

## Step 7 — Train the network

**Time:** about 30 minutes of your time, plus a few minutes of computer time.

**What to do.** `src/model.py` and `src/train.py` are already written. First make sure the wired-up model works:

```bash
pytest tests/test_model.py tests/test_gradients.py -q
```

`tests/test_gradients.py` is the full safety net: it checks ReLU, Dense, softmax-CE, and the whole model against numerical gradients. All of these should be green before you spend time training.

Then train the recommended setup (784 hidden-less pixels → 128 ReLU units → 10 digits):

```bash
python -m src.train --epochs 8 --hidden 128 --lr 0.1 --momentum 0.9 --batch-size 64
```

You should reach roughly **97%** test accuracy. The exact number moves a little with the random seed and how busy your machine is. If you land far below 90%, something in an earlier step is still wrong — go back to the gradient checks rather than stacking more epochs.

**The math, in plain English.** One *epoch* is one full pass over the 50,000 training images. We don't show all 50,000 at once; we send them in *mini-batches* of 64. Each batch: forward (compute the loss), backward (compute the gradients), SGD step (nudge the weights). After each epoch, the script reports train and validation accuracy and writes `outputs/history.png`.

Validation accuracy is the number to watch. If train accuracy keeps climbing and validation accuracy stalls or drops, the model is memorising — but with 128 hidden units and 8 epochs that should not be a real problem here.

---

## Step 8 — Evaluate, plot, and write up the README

**Time:** about 30–45 minutes.

**What to do.** `python -m src.train` already writes, under `outputs/`:

- `history.png` — loss and accuracy curves
- `test_confusion_matrix.png` — where the remaining mistakes are
- `test_misclassified.png` — actual digits the model got wrong
- `summary.json` and `model.npz`

Open the plots. Look at the confusion matrix: which digits get mixed up? 4 vs 9 and 3 vs 5 are classic. Look at the misclassified grid: some will be messy handwriting that you would also hesitate on.

Then fill in `README.md`. It is a portfolio template: results, plots, and a "What I learned" section. Write that last section in your own words. A short, specific paragraph beats a generic one.

**What "done" looks like.** A README someone else can clone, run, and understand, with your real accuracy number and your real plots.

---

## If you get stuck

- Read the docstring of the method you are writing one more time. The shapes and the formulas are already there.
- Print `.shape` of every array you create. A wrong shape is the most common bug, and the easiest one to catch.
- Run *one* test file, not the whole suite, so the error is about the thing you just wrote: `pytest tests/test_dense.py -q`
- If a numerical gradient check fails, your backward pass is wrong. Don't "fix" it by training longer.
- If training loss becomes `nan`, you probably overflowed in softmax (forget to subtract the max) or used a huge learning rate.

## Stretch ideas, once it works

These are optional and not needed for the README.

- Add a second hidden layer, e.g. `784-256-128-10`, and compare test accuracy.
- Decay the learning rate after a few epochs.
- Plot a few of the first-layer weights reshaped to 28×28. Sometimes they look like faint strokes or blobs.
- Swap in a different random seed and check that you still land in the same accuracy range.
