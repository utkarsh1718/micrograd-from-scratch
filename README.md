# micrograd-from-scratch

A tiny scalar-valued **autograd engine** and a PyTorch-like **neural network library** on top of it, written in pure Python (no NumPy).

I rebuilt this from scratch after following Andrej Karpathy's lecture
[*The spelled-out intro to neural networks and backpropagation: building micrograd*](https://www.youtube.com/watch?v=VMj-3S1tku0).
The original project is [karpathy/micrograd](https://github.com/karpathy/micrograd) (MIT License).

## What's inside

| File | What it does |
|---|---|
| `micrograd/engine.py` | `Value` class: builds the computation graph and runs backprop with the chain rule |
| `micrograd/nn.py` | `Neuron`, `Layer`, `MLP`, plus an `SGD` optimiser and `mse_loss` / `hinge_loss` |
| `micrograd/viz.py` | Draws the computation graph with Graphviz |
| `tests/test_engine.py` | Checks every gradient against a numerical (finite-difference) derivative |
| `examples/train_moons.py` | Trains an MLP to classify the two-moons dataset |

### What I added beyond the lecture
- More operations: `sigmoid`, `exp`, `log`, plus `tanh` and `relu`
- Choice of activation per network (`tanh`, `relu`, `sigmoid`)
- An `SGD` optimiser class and reusable loss functions
- Gradient-check tests that need no PyTorch
- A pure-Python two-moons dataset generator (no scikit-learn)

## Example

```python
from micrograd import Value

a = Value(2.0, label="a")
b = Value(-3.0, label="b")
c = (a * b + b ** 2).tanh()
c.backward()
print(a.grad, b.grad)
```

Training a network:

```python
from micrograd import MLP, SGD, mse_loss

xs = [[2.0, 3.0, -1.0], [3.0, -1.0, 0.5], [0.5, 1.0, 1.0], [1.0, 1.0, -1.0]]
ys = [1.0, -1.0, -1.0, 1.0]

model = MLP(3, [4, 4, 1])
opt = SGD(model.parameters(), lr=0.05)

for step in range(100):
    loss = mse_loss([model(x) for x in xs], ys)
    opt.zero_grad()
    loss.backward()
    opt.step()
print(loss)
```

## Run it

```bash
python tests/test_engine.py        # or: pip install pytest && pytest -q
python examples/train_moons.py     # ~1-2 min, reaches ~100% accuracy
```

Results on two-moons (MLP 2 → 16 → 16 → 1, ReLU, 337 parameters):

```
step   0  loss 0.9021  accuracy 50.0%
step  50  loss 0.0727  accuracy 98.0%
step  99  loss 0.0201  accuracy 100.0%
```

## How backprop works here (short version)

1. Every arithmetic op on `Value`s creates a new `Value` that remembers its inputs and a small `_backward` function holding the local derivative.
2. `loss.backward()` topologically sorts the graph, sets `loss.grad = 1`, and calls each node's `_backward` in reverse order.
3. Gradients are **accumulated** (`+=`), so a value used in several places gets the sum of all its contributions.

## License

MIT — see [LICENSE](LICENSE). Original work © Andrej Karpathy.
