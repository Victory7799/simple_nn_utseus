# simple_nn_utseus

A simple, educational neural network library implemented from scratch in NumPy.

## Installation

```bash
pip install -e .
```

## Usage

```python
from simple_nn_utseus import (
    load_mnist_from_csv, Dense, ReLU, train_network, set_random_seed
)

set_random_seed(42)
X_train, y_train, X_val, y_val, X_test, y_test = load_mnist_from_csv(
    "mnist_train.csv", "mnist_test.csv", val_split=0.1
)
network = [Dense(784, 64), ReLU(), Dense(64, 10)]
train_network(network, X_train, y_train, X_val, y_val, num_epochs=10)
```

## Structure

- `simple_nn_utseus.data` — MNIST CSV loading (`load_mnist_from_csv`)
- `simple_nn_utseus.layers` — `Layer`, `Dense`, `ReLU`, `Sigmoid`
- `simple_nn_utseus.losses` — `softmax_crossentropy_with_logits`, `softmax`
- `simple_nn_utseus.training` — `forward`, `predict`, `train`, `train_network`
- `simple_nn_utseus.utils` — `set_random_seed`, `print_network_architecture`

Modules prefixed with `_` are internal and not exported.

## Tests

```bash
pytest tests/ -v
```
