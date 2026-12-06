"""
Gradient checks: compare backprop gradients against numerical derivatives
(central finite differences). No PyTorch needed.
Run with:  python -m pytest -q   (or  python tests/test_engine.py)
"""
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from micrograd import Value, MLP  # noqa: E402

EPS = 1e-6
TOL = 1e-4


def numerical_grad(f, xs, i):
    plus = list(xs); plus[i] += EPS
    minus = list(xs); minus[i] -= EPS
    return (f(*plus) - f(*minus)) / (2 * EPS)


def check(f, xs):
    vals = [Value(x) for x in xs]
    out = f(*vals)
    out.backward()
    for i, v in enumerate(vals):
        num = numerical_grad(lambda *a: f(*[Value(t) for t in a]).data, xs, i)
        assert abs(v.grad - num) < TOL, f"input {i}: autograd {v.grad} vs numeric {num}"


def test_add_mul():
    check(lambda a, b: a * b + b * 3 - a, [2.0, -3.0])


def test_pow_div():
    check(lambda a, b: (a ** 3) / b + 1 / a, [1.5, 2.5])


def test_activations():
    check(lambda a: a.tanh() + a.sigmoid() + a.relu(), [0.7])


def test_exp_log():
    check(lambda a, b: (a * b).exp().log() + (a + 2).log(), [0.3, 1.2])


def test_reused_node():
    # same node used twice -> gradients must accumulate (the "+=" bug from the lecture)
    check(lambda a: a + a * a, [3.0])


def test_karpathy_sanity():
    # the sanity check from the lecture / original repo
    x = Value(-4.0)
    z = 2 * x + 2 + x
    q = z.relu() + z * x
    h = (z * z).relu()
    y = h + q + q * x
    y.backward()
    assert abs(y.data - (-20.0)) < 1e-9
    assert abs(x.grad - 46.0) < 1e-9


def test_mlp_learns():
    import random
    random.seed(0)
    xs = [[2.0, 3.0, -1.0], [3.0, -1.0, 0.5], [0.5, 1.0, 1.0], [1.0, 1.0, -1.0]]
    ys = [1.0, -1.0, -1.0, 1.0]
    model = MLP(3, [4, 4, 1])
    for _ in range(100):
        loss = sum((model(x) - y) ** 2 for x, y in zip(xs, ys))
        model.zero_grad()
        loss.backward()
        for p in model.parameters():
            p.data -= 0.05 * p.grad
    assert loss.data < 0.05


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
