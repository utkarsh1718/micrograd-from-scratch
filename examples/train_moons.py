"""
Train a small MLP to separate two interleaving half-moons — pure Python,
no numpy or sklearn needed. Run:  python examples/train_moons.py
"""
import math
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from micrograd import MLP, SGD, hinge_loss  # noqa: E402


def make_moons(n=100, noise=0.1, seed=1337):
    rng = random.Random(seed)
    X, y = [], []
    for i in range(n):
        t = math.pi * rng.random()
        if i % 2 == 0:
            X.append([math.cos(t), math.sin(t)]); y.append(-1)
        else:
            X.append([1 - math.cos(t), 0.5 - math.sin(t)]); y.append(1)
        X[-1] = [c + rng.gauss(0, noise) for c in X[-1]]
    return X, y


def main():
    random.seed(1337)
    X, y = make_moons()
    model = MLP(2, [16, 16, 1], activation="relu")
    opt = SGD(model.parameters())
    print(f"MLP 2 -> 16 -> 16 -> 1, parameters: {len(model.parameters())}")

    for step in range(100):
        scores = [model(x) for x in X]
        data_loss = hinge_loss(scores, y)
        reg_loss = 1e-4 * sum(p * p for p in model.parameters())   # L2 regularisation
        loss = data_loss + reg_loss
        acc = sum((s.data > 0) == (yi > 0) for s, yi in zip(scores, y)) / len(y)

        opt.zero_grad()
        loss.backward()
        opt.lr = 1.0 - 0.9 * step / 100                           # linear LR decay
        opt.step()

        if step % 10 == 0 or step == 99:
            print(f"step {step:3d}  loss {loss.data:.4f}  accuracy {acc * 100:.1f}%")


if __name__ == "__main__":
    main()
