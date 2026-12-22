# clocknet

A small neural network learns to add numbers on a 59-hour clock. This repo opens it up to see how it does it, and finds trigonometry.

It is written from scratch in numpy, with the gradients worked out by hand. There is no PyTorch and no autograd.

## What happens

The network sees 40% of all pairs `(a, b)` and must predict `(a + b) mod 59`. It is tested on the other 60%.

![Accuracy during training](figures/curves.png)

1. **It memorises first.** By step 120 it gets every training pair right and almost every new pair wrong.
2. **Then it understands.** By about step 1,000 it gets every new pair right too. This delay is called grokking.
3. **Weight decay is what gets it there.** Without it, the network was still at about 10% on new pairs after 3,000 steps.

This held for all 5 random seeds at p = 59, and for p = 43, 53 and 71.

## What it learned

Nobody told the network about waves. But plot one neuron's weights against the input number and you get a cosine:

![Four neurons and their cosines](figures/waves.png)

Each neuron squares the sum of two waves of the same frequency. That product contains the wave of the *sum*:

```
(cos x + cos y)²  =  cos(x + y) + cos(x − y) + 1 + ½cos 2x + ½cos 2y
```

The `cos(x + y)` part is the answer, and the rest cancels when many neurons with different shifts are added up. For that to work, each neuron's output shift must equal the sum of its two input shifts. In the trained network it does, to within about half a degree for the typical neuron.

To check that this is the whole story, `rebuild()` throws away every learned number except one frequency, plus a size and shift for each neuron and layer. The rebuilt network still gets **100%** of new pairs right.

## The surprise: networks that only memorised already hold the rule

The same rebuild works on networks that never grokked. Trained on 104 pairs, the network gets 0.1% of new pairs right. Rebuilt from pure waves, it gets 81%.

![Accuracy before and after rebuilding](figures/hidden.png)

So for this task, memorising does not come before the rule. With 40% of the pairs, the rule is there within about 20 steps, buried under noise, and weight decay clears the noise away.

A result like this could easily come from the method itself, so there are four checks:

| Check | Rebuilt score | What it shows |
|---|---|---|
| Untrained network | 2% | The rebuild does not contain the answer |
| Scrambled answers | 2% | It needs a real rule in the data |
| Trained on `a − b` | 100% | It does not simply favour addition |
| Trained on `a × b` | 2% | It fails when waves are the wrong shape for the rule |

Chance is 1 in 59, or 1.7%.

**The catch:** the rebuild assumes the answer is made of waves that share a frequency. That assumption does a lot of the work, and it comes from knowing the solution already. This shows the information is in the weights. It is not a way to rescue a network when you don't know what it should have learned.

## Run it

```
pip install -r requirements.txt
python -m pytest        # 5 tests, a few seconds
python experiments.py   # seeds, primes, less data: about 4 minutes on 2 cores
python hidden.py        # the hidden-rule checks: about 3 minutes
python figures.py       # redraws the figures
```

| File | What it does |
|---|---|
| `clocknet.py` | the network, its gradients, AdamW and the training loop |
| `analyse.py` | finds the waves and rebuilds the network from them |
| `experiments.py`, `hidden.py` | produce `results.json` and `hidden.json` |
| `test_clocknet.py` | includes a brute-force gradient check and a hand-built cosine network that is exact with no training |

## What is new here, and what isn't

The main ideas are other people's. This is an independent, from-scratch reproduction with extra controls.

- Grokking: Power et al., [Grokking](https://arxiv.org/abs/2201.02177) (2022)
- The waves, found in a transformer: Nanda et al., [Progress measures for grokking via mechanistic interpretability](https://arxiv.org/abs/2301.05217) (2023)
- This architecture, with an exact solution by hand: Gromov, [Grokking modular arithmetic](https://arxiv.org/abs/2301.02679) (2023)
- The rule being present before grokking, shown by replacing weights with ideal waves in ReLU networks: Swaroop, [Latent Algorithmic Structure Precedes Grokking](https://arxiv.org/abs/2603.23784) (2026)

It is one small task and one architecture. Nothing here says large models work the same way.

MIT licence.
