# Deep Learning with PyTorch

This repository contains a hands-on PyTorch notebook covering core deep neural
network building blocks, training utilities, transfer learning, learning-rate
scheduling, regularization, dropout, and Monte Carlo dropout on Fashion-MNIST.

The main notebook is:

- `notebooks/deep_neural_nets.ipynb`

## What Is Covered

The notebook walks through practical neural network concepts in PyTorch:

- weight initialization with He/Kaiming initialization
- activation functions including ReLU, Leaky ReLU, and ELU
- batch normalization and layer normalization
- gradient clipping
- Fashion-MNIST loading and preprocessing
- training, validation, and evaluation loops
- multiclass classification with cross-entropy loss
- binary classification with `BCEWithLogitsLoss`
- transfer learning from one Fashion-MNIST task to another
- learning-rate schedulers, including exponential decay
- L1 and L2 regularization
- optimizer weight decay with parameter groups
- dropout regularization
- Monte Carlo dropout for uncertainty estimates

## Project Structure

```text
.
|-- notebooks/
|   `-- deep_neural_nets.ipynb
|-- README.md
|-- requirements.txt
`-- .gitignore
```

## Notebook Notes

The notebook has two main experimental flows.

First, it builds a multiclass Fashion-MNIST model on a subset of classes and
then reuses its learned hidden layers for a smaller binary classification task.
This section demonstrates a typical transfer-learning workflow:

1. Train a base model on the larger source task.
2. Copy the reusable hidden layers.
3. Replace the output layer for the target task.
4. Freeze the reused layers for initial training.
5. Unfreeze part of the network for fine-tuning.

Second, it returns to full 10-class Fashion-MNIST classification and explores
training improvements and regularization strategies. The final cells define a
dedicated Fashion-MNIST model builder so scheduler tests, L1/L2 examples,
weight-decay examples, dropout training, and Monte Carlo dropout all refer to
the correct model and helper functions.

## Recent Fixes

The final notebook cells had mismatched variable and function names from earlier
experiments. The corrected version now:

- uses `build_fashion_mnist_model()` instead of an undefined `build_model()`
- creates scheduler models, optimizers, and schedulers that belong together
- defines `test_optimizer()` for non-scheduler optimizer experiments
- uses the configured `device` variable instead of hard-coded CUDA placement
- fixes the He initialization helper to call `nn.init.kaiming_uniform_`
- averages training losses with normal Python arithmetic instead of calling
  `torch.mean()` on a Python list
- keeps dropout and Monte Carlo dropout mapped to the same trained dropout model

## Setup

Create and activate a virtual environment:

```bash
python -m venv .venv
```

On Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

On macOS/Linux:

```bash
source .venv/bin/activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

If you want CUDA acceleration, install the PyTorch build that matches your GPU
and CUDA version from the official PyTorch installation page:

<https://pytorch.org/get-started/locally/>

## Running the Notebook

Start Jupyter:

```bash
jupyter notebook
```

Then open:

```text
notebooks/deep_neural_nets.ipynb
```

Fashion-MNIST is loaded through `sklearn.datasets.fetch_openml`, so the first
run needs an internet connection to download the dataset. Later runs can use the
local OpenML cache.

## Main Dependencies

- Python 3.10 or newer
- PyTorch
- TorchMetrics
- scikit-learn
- NumPy
- Matplotlib
- Jupyter

## Reproducibility

Several cells set `torch.manual_seed(...)` before model creation. Exact results
can still vary by hardware backend, PyTorch version, and whether the notebook is
run on CPU, CUDA, or MPS.

## Suggested Learning Path

Run the notebook from top to bottom once to build the full context. After that,
the most useful sections to revisit independently are:

1. model initialization and normalization
2. training/evaluation helper functions
3. transfer learning with frozen and unfrozen layers
4. scheduler experiments
5. L1/L2 regularization and optimizer weight decay
6. dropout and Monte Carlo dropout
