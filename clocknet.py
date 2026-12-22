"""A two-layer neural network that learns (a + b) mod p. Plain numpy, gradients worked out by hand.

    score(c | a, b) = sum over neurons j of  C[j, c] * (A[a, j] + B[b, j]) ** 2

A and B turn the two inputs into numbers, squaring is the only non-linear step, and C turns the
result into a score for each possible answer.
"""
import numpy as np


class ClockNet:
    def __init__(self, p, hidden, rng):
        scale = 1 / np.sqrt(hidden)
        self.p = p
        self.params = {
            "A": rng.normal(0, scale, (p, hidden)),
            "B": rng.normal(0, scale, (p, hidden)),
            "C": rng.normal(0, scale, (hidden, p)),
        }

    def scores(self, a, b):
        return ((self.params["A"][a] + self.params["B"][b]) ** 2) @ self.params["C"]

    def loss_and_grads(self, a, b, y):
        A, B, C = self.params["A"], self.params["B"], self.params["C"]
        n = len(y)
        z = A[a] + B[b]                                   # what each neuron receives
        h = z**2                                          # what each neuron sends out
        s = h @ C                                         # one score per answer
        s = s - s.max(1, keepdims=True)                   # avoids overflow, changes nothing else
        prob = np.exp(s)
        prob /= prob.sum(1, keepdims=True)
        loss = -np.log(prob[np.arange(n), y] + 1e-300).mean()

        ds = prob                                         # d loss / d score = probability - truth
        ds[np.arange(n), y] -= 1
        ds /= n
        dz = (ds @ C.T) * 2 * z                           # chain rule back through the square
        # Each row of A was used by every pair containing that number, so its gradients add up.
        one_hot = np.eye(self.p)
        return loss, {"A": one_hot[a].T @ dz, "B": one_hot[b].T @ dz, "C": h.T @ ds}


class AdamW:
    """Adam with weight decay applied separately, as in Loshchilov and Hutter (2019)."""

    def __init__(self, params, lr, decay, b1=0.9, b2=0.98, eps=1e-8):
        self.params, self.lr, self.decay, self.b1, self.b2, self.eps = params, lr, decay, b1, b2, eps
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(self, grads):
        self.t += 1
        for k, g in grads.items():
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * g**2
            m = self.m[k] / (1 - self.b1**self.t)
            v = self.v[k] / (1 - self.b2**self.t)
            self.params[k] -= self.lr * (m / (np.sqrt(v) + self.eps) + self.decay * self.params[k])


def dataset(p, train_share, rng):
    """Every pair (a, b), split at random. The network never sees the test pairs."""
    pairs = np.array([(a, b) for a in range(p) for b in range(p)])
    order = rng.permutation(len(pairs))
    cut = int(train_share * len(pairs))
    pick = lambda i: (pairs[i, 0], pairs[i, 1], pairs[i].sum(1) % p)
    return pick(order[:cut]), pick(order[cut:])


def accuracy(net, data):
    a, b, y = data
    return float((net.scores(a, b).argmax(1) == y).mean())


def train(p=59, hidden=256, train_share=0.4, steps=3000, lr=2e-3, decay=1.0, seed=0, every=20):
    rng = np.random.default_rng(seed)
    train_set, test_set = dataset(p, train_share, rng)
    net = ClockNet(p, hidden, rng)
    opt = AdamW(net.params, lr, decay)
    history = []
    for step in range(steps + 1):
        loss, grads = net.loss_and_grads(*train_set)
        if step % every == 0:
            history.append((step, float(loss), accuracy(net, train_set), accuracy(net, test_set)))
        opt.step(grads)
    return net, np.array(history), train_set, test_set
