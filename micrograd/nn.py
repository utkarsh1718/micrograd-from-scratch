"""
nn.py — a tiny PyTorch-like neural network library on top of Value.
"""
import random
from micrograd.engine import Value


class Module:
    def zero_grad(self):
        for p in self.parameters():
            p.grad = 0.0

    def parameters(self):
        return []


class Neuron(Module):
    def __init__(self, nin, activation="tanh"):
        self.w = [Value(random.uniform(-1, 1)) for _ in range(nin)]
        self.b = Value(0.0)
        self.activation = activation

    def __call__(self, x):
        act = sum((wi * xi for wi, xi in zip(self.w, x)), self.b)
        if self.activation == "tanh":
            return act.tanh()
        if self.activation == "relu":
            return act.relu()
        if self.activation == "sigmoid":
            return act.sigmoid()
        return act  # "linear"

    def parameters(self):
        return self.w + [self.b]

    def __repr__(self):
        return f"{self.activation}Neuron({len(self.w)})"


class Layer(Module):
    def __init__(self, nin, nout, **kwargs):
        self.neurons = [Neuron(nin, **kwargs) for _ in range(nout)]

    def __call__(self, x):
        out = [n(x) for n in self.neurons]
        return out[0] if len(out) == 1 else out

    def parameters(self):
        return [p for n in self.neurons for p in n.parameters()]

    def __repr__(self):
        return f"Layer[{', '.join(str(n) for n in self.neurons)}]"


class MLP(Module):
    """Multi-layer perceptron. Hidden layers use `activation`; last layer is linear."""

    def __init__(self, nin, nouts, activation="tanh"):
        sizes = [nin] + nouts
        self.layers = [
            Layer(sizes[i], sizes[i + 1],
                  activation=activation if i != len(nouts) - 1 else "linear")
            for i in range(len(nouts))
        ]

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]

    def __repr__(self):
        return f"MLP[{', '.join(str(l) for l in self.layers)}]"


# ---------------------------------------------------------------------- #
# Optimiser and losses (my additions beyond the lecture)
# ---------------------------------------------------------------------- #
class SGD:
    def __init__(self, params, lr=0.05):
        self.params = list(params)
        self.lr = lr

    def zero_grad(self):
        for p in self.params:
            p.grad = 0.0

    def step(self):
        for p in self.params:
            p.data -= self.lr * p.grad


def mse_loss(preds, targets):
    return sum((p - t) ** 2 for p, t in zip(preds, targets)) * (1.0 / len(preds))


def hinge_loss(scores, labels):
    """SVM max-margin loss; labels are +1 / -1."""
    return sum((1 + -y * s).relu() for s, y in zip(scores, labels)) * (1.0 / len(scores))
