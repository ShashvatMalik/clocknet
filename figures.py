"""Draws the README figures from results.json and hidden.json, plus one freshly trained network."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from clocknet import train
from analyse import alive, main_frequency, purity, spectrum

BLUE, ORANGE, AQUA, INK, GREY = "#257de0", "#f47230", "#00b894", "#191919", "#666666"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "text.color": INK, "axes.labelcolor": GREY,
    "xtick.color": GREY, "ytick.color": GREY, "axes.edgecolor": "#d5d5d5", "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": "#ececec", "axes.axisbelow": True,
    "xtick.major.size": 0, "ytick.major.size": 0, "savefig.dpi": 200,
})


def title(ax, text):
    ax.set_title(text, loc="left", fontsize=12.5, fontweight="bold", color=INK, pad=12)


def percent(ax):
    ax.set_ylim(-3, 105)
    ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])


def curves(hidden):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)
    for ax, name, heading in ((axes[0], "normal", "With weight decay: memorises, then gets it"),
                              (axes[1], "no decay", "Without: memorises and stays stuck")):
        c = np.array(next(r["curve"] for r in hidden if r["name"] == name and r["seed"] == 0))
        for column, colour, label in ((1, BLUE, "pairs it trained on"), (2, ORANGE, "new pairs"),
                                      (3, AQUA, "new pairs, after rebuilding it from pure waves")):
            ax.plot(c[:, 0], 100 * c[:, column], color=colour, lw=2, label=label)
        percent(ax)
        ax.set_xlabel("training step")
        title(ax, heading)
    axes[0].set_ylabel("answers right")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=3)
    fig.savefig("figures/curves.png")


def waves(net):
    A, t = net.params["A"], np.arange(net.p)
    freq, pure = main_frequency(A), np.where(alive(net), purity(A), 0)
    amp, phase = spectrum(A)
    chosen = [next(j for j in np.argsort(-pure) if freq[j] == f) for f in (1, 2, 3, 5)]
    fig, axes = plt.subplots(2, 2, figsize=(11, 5.4), sharex=True)
    smooth = np.linspace(0, net.p - 1, 500)
    for ax, j in zip(axes.flat, chosen):
        f = freq[j]
        ax.plot(smooth, 2 / net.p * amp[f - 1, j] * np.cos(2 * np.pi * f * smooth / net.p + phase[f - 1, j])
                + A[:, j].mean(), color=ORANGE, lw=1.6, label="best-fitting cosine")
        ax.plot(t, A[:, j], "o", ms=5, color=BLUE, mec="white", mew=0.6, label="learned weight")
        title(ax, f"Neuron {j}: {f} wave{'s' if f > 1 else ''} around the clock")
    for ax in axes[1]:
        ax.set_xlabel("input number a")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1), h_pad=2, w_pad=3)
    fig.savefig("figures/waves.png")


def hidden_rule(hidden):
    rows = [("a + b, 40% of pairs", "no decay"), ("a + b, 10%", "10% of data"), ("a + b, 5%", "5% of data"),
            ("a + b, 3% (104 pairs)", "3% of data"), ("a − b, 40%", "a - b"),
            ("a × b, 40%", "a * b"), ("scrambled answers, 40%", "shuffled answers")]
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    for y, (_, name) in enumerate(rows):
        end = np.array([r["curve"][-1] for r in hidden if r["name"] == name])
        before, after = 100 * end[:, 2].mean(), 100 * end[:, 3].mean()
        ax.plot([before, after], [y, y], color="#d5d5d5", lw=2, zorder=1)
        ax.plot(before, y, "o", ms=10, color=ORANGE, mec="white", mew=1.5, label="as trained" if not y else None)
        ax.plot(after, y, "o", ms=10, color=AQUA, mec="white", mew=1.5,
                label="rebuilt from pure waves" if not y else None)
        ax.text(max(before, after) + 2.5, y, f"{before:.0f}% → {after:.0f}%" if before >= 1 else f"{before:.1f}% → {after:.0f}%",
                va="center", fontsize=10.5, color=INK)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], color=INK)
    ax.invert_yaxis()
    ax.set_xlim(-3, 122)
    ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("right on new pairs, average of 3 runs without weight decay")
    title(ax, "The rule is already inside networks that only memorised")
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig("figures/hidden.png")


if __name__ == "__main__":
    hidden = json.load(open("hidden.json"))
    curves(hidden)
    hidden_rule(hidden)
    waves(train()[0])
