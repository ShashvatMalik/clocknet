"""Is the right answer already inside a network that has only memorised? And is that a trick of the method?

For each case this trains a network and, every 20 steps, rebuilds it from pure waves and tests the rebuild
on pairs the network never saw. Two controls should stay at chance (1 in p) if the method is honest:
  untrained       the rebuild at step 0, before any learning
  shuffled        the same training on scrambled answers, where there is no rule to find

Two more cases check that the rebuild does not simply favour addition: subtraction, which waves can also
express, and multiplication, which waves of this kind cannot.
"""
import json, os
os.environ.setdefault("OMP_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from clocknet import ClockNet, AdamW, dataset, accuracy
from analyse import rebuild

RULES = {"a-b": lambda a, b: a - b, "a*b": lambda a, b: a * b}


def follow(case):
    name, decay, share, answers, seed, steps = case
    p, rng = 59, np.random.default_rng(seed)
    seen, unseen = dataset(p, share, rng)
    if answers == "shuffled":
        seen = (seen[0], seen[1], rng.permutation(seen[2]))
    elif answers in RULES:
        seen, unseen = ((a, b, RULES[answers](a, b) % p) for a, b, _ in (seen, unseen))
    net = ClockNet(p, 256, rng)
    opt = AdamW(net.params, 2e-3, decay)
    curve = []
    for step in range(steps + 1):
        if step % 20 == 0:
            curve.append([step, accuracy(net, seen), accuracy(net, unseen), accuracy(rebuild(net), unseen)])
        opt.step(net.loss_and_grads(*seen)[1])
    return dict(name=name, decay=decay, share=share, seed=seed, curve=curve)


CASES = [c for s in range(3) for c in (
    ("normal", 1.0, 0.4, "a+b", s, 1500),
    ("no decay", 0.0, 0.4, "a+b", s, 1500),
    ("10% of data", 0.0, 0.1, "a+b", s, 1500),
    ("shuffled answers", 0.0, 0.4, "shuffled", s, 1500),
    ("shuffled answers, decay", 1.0, 0.4, "shuffled", s, 1500),
    ("a - b", 0.0, 0.4, "a-b", s, 1500),
    ("a * b", 0.0, 0.4, "a*b", s, 1500),
    ("7% of data", 0.0, 0.07, "a+b", s, 1500),
    ("5% of data", 0.0, 0.05, "a+b", s, 1500),
    ("3% of data", 0.0, 0.03, "a+b", s, 1500),
)]

if __name__ == "__main__":
    with ProcessPoolExecutor() as pool:
        results = list(pool.map(follow, CASES))
    for r in results:
        c = np.array(r["curve"])
        hit = lambda col: next((int(x[0]) for x in c if x[col] >= 0.99), None)
        print(f"{r['name']:24} seed {r['seed']}  start rebuilt {c[0,3]:.3f} | end train {c[-1,1]:.3f} test {c[-1,2]:.3f} "
              f"rebuilt {c[-1,3]:.3f} | 99% at: train {hit(1)} test {hit(2)} rebuilt {hit(3)}")
    json.dump(results, open("hidden.json", "w"))
