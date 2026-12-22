"""Tools for looking inside a trained ClockNet."""
import numpy as np
from clocknet import ClockNet


def spectrum(W):
    """Splits each column of W into waves. Returns amplitude and phase for frequency 1 .. (p-1)/2."""
    F = np.fft.rfft(W, axis=0)[1:]
    return np.abs(F), np.angle(F)


def main_frequency(W):
    amp, _ = spectrum(W)
    return amp.argmax(0) + 1


def purity(W):
    """Share of each neuron's variation that a single wave explains. 1.0 is a perfect cosine."""
    power = spectrum(W)[0] ** 2
    return power.max(0) / power.sum(0)


def alive(net, cutoff=0.01):
    """Weight decay switches unused neurons off. This finds the ones still doing something."""
    A, B, C = (net.params[k] for k in "ABC")
    size = np.linalg.norm(A, axis=0) * np.linalg.norm(B, axis=0) * np.linalg.norm(C, axis=1)
    return size > cutoff * size.max()


def rebuild(net):
    """Throws every learned number away except one frequency, size and phase per neuron and layer,
    then rebuilds the whole network from pure cosines."""
    clean = ClockNet(net.p, net.params["A"].shape[1], np.random.default_rng(0))
    t = 2 * np.pi * np.arange(net.p)[:, None] / net.p
    freq = main_frequency(net.params["A"])
    j = np.arange(len(freq))
    for key in "ABC":
        W = net.params[key].T if key == "C" else net.params[key]
        amp, phase = spectrum(W)
        wave = 2 / net.p * amp[freq - 1, j] * np.cos(t * freq + phase[freq - 1, j])
        wave[:, ~alive(net)] = 0
        clean.params[key] = wave.T if key == "C" else wave
    return clean


def keep_frequencies(net, freqs, remove=False):
    """A copy that keeps only the neurons tuned to `freqs`, or everything except them."""
    copy = ClockNet(net.p, net.params["A"].shape[1], np.random.default_rng(0))
    use = np.isin(main_frequency(net.params["A"]), freqs)
    copy.params = {k: v.copy() for k, v in net.params.items()}
    copy.params["C"][use if remove else ~use] = 0
    return copy


def phase_error(net):
    """The trig identity needs phase(C) = phase(A) + phase(B). Returns how far off each live neuron is, in degrees."""
    freq, j = main_frequency(net.params["A"]) - 1, np.arange(net.params["A"].shape[1])
    pa, pb, pc = (spectrum(W)[1][freq, j] for W in (net.params["A"], net.params["B"], net.params["C"].T))
    return np.degrees(np.abs(np.angle(np.exp(1j * (pc - pa - pb)))))[alive(net)]
