"""Reruns every number in the README. Takes a few minutes and writes results.json."""
import json, os
os.environ.setdefault("OMP_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from clocknet import train, accuracy
from analyse import alive, main_frequency, phase_error, purity, rebuild

RUNS = (
    [dict(group="seeds", seed=s) for s in range(5)]
    + [dict(group="no decay", decay=0.0, seed=s) for s in range(3)]
    + [dict(group="less data", train_share=t) for t in (0.1, 0.2, 0.3)]
    + [dict(group="other primes", p=p) for p in (43, 53, 71)]
)


def first_step(history, column, level=0.99):
    """The first recorded step at which an accuracy reached `level`, or None if it never did."""
    return next((int(row[0]) for row in history if row[column] >= level), None)


def run(settings):
    options = {k: v for k, v in settings.items() if k != "group"}
    net, history, seen, unseen = train(**options)
    live = alive(net)
    freq = [main_frequency(W)[live] for W in (net.params["A"], net.params["B"], net.params["C"].T)]
    return dict(
        settings,
        train_99=first_step(history, 2), test_99=first_step(history, 3),
        train_acc=accuracy(net, seen), test_acc=accuracy(net, unseen),
        rebuilt_test_acc=accuracy(rebuild(net), unseen),
        live_neurons=int(live.sum()),
        same_frequency=float(np.mean((freq[0] == freq[1]) & (freq[1] == freq[2]))),
        purity=float(np.mean(purity(net.params["A"])[live])),
        phase_error=float(np.median(phase_error(net))),
        history=[[round(float(v), 5) for v in row] for row in history],
    )


if __name__ == "__main__":
    with ProcessPoolExecutor() as pool:
        results = list(pool.map(run, RUNS))
    for r in results:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k != "history"})
    json.dump(results, open("results.json", "w"))
