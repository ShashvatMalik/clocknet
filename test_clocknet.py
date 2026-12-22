import numpy as np
from clocknet import ClockNet, accuracy, dataset, train
from analyse import phase_error, purity, rebuild


def test_gradients_match_brute_force():
    """Nudges every weight up and down and checks the hand-derived gradients against the real slope."""
    rng = np.random.default_rng(1)
    net = ClockNet(7, 5, rng)
    a, b = rng.integers(0, 7, 20), rng.integers(0, 7, 20)
    y = (a + b) % 7
    _, grads = net.loss_and_grads(a, b, y)
    for key, W in net.params.items():
        for i in np.ndindex(W.shape):
            old = W[i]
            W[i] = old + 1e-5
            up = net.loss_and_grads(a, b, y)[0]
            W[i] = old - 1e-5
            down = net.loss_and_grads(a, b, y)[0]
            W[i] = old
            assert abs((up - down) / 2e-5 - grads[key][i]) < 1e-8


def test_seen_and_unseen_pairs_never_overlap():
    seen, unseen = dataset(13, 0.4, np.random.default_rng(0))
    s, u = set(zip(seen[0], seen[1])), set(zip(unseen[0], unseen[1]))
    assert not s & u and len(s) + len(u) == 169
    assert all((seen[0] + seen[1]) % 13 == seen[2])


def test_hand_built_cosine_network_is_exact():
    """No training at all: writing the trig identity straight into the weights solves the task."""
    p, freqs, shifts = 23, np.arange(1, 12), np.arange(4) * np.pi / 4
    t = 2 * np.pi * np.arange(p)[:, None] / p
    f, s = (m.ravel() for m in np.meshgrid(freqs, shifts))
    net = ClockNet(p, len(f), np.random.default_rng(0))
    net.params = {"A": np.cos(t * f + s), "B": np.cos(t * f + s), "C": np.cos(t * f + 2 * s).T}
    everything, _ = dataset(p, 1.0, np.random.default_rng(0))
    assert accuracy(net, everything) == 1.0
    assert purity(net.params["A"]).min() > 0.999 and phase_error(net).max() < 1e-6


def test_memorised_network_hides_the_rule():
    net, _, seen, unseen = train(p=43, hidden=192, decay=0.0, steps=400)
    assert accuracy(net, seen) == 1.0
    assert accuracy(net, unseen) < 0.3
    assert accuracy(rebuild(net), unseen) > 0.95


def test_untrained_network_hides_nothing():
    net = ClockNet(43, 192, np.random.default_rng(0))
    _, unseen = dataset(43, 0.4, np.random.default_rng(0))
    assert accuracy(rebuild(net), unseen) < 0.1
