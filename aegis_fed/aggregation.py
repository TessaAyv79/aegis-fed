"""Aggregation rules. FedAvg is the baseline; the others try to survive a malicious member."""
import numpy as np


def clip(U, c):
    n = np.linalg.norm(U, axis=1, keepdims=True)
    return U * np.minimum(1, c / (n + 1e-12))


def fedavg(U, n, **_):                      # McMahan et al. (2017)
    return np.average(U, axis=0, weights=n)


def clipped_mean(U, n, **_):                # one capped, equal voice each; the cap is the median norm
    return clip(U, np.median(np.linalg.norm(U, axis=1))).mean(0)


def median(U, n, **_):                      # Yin et al. (2018)
    return np.median(U, axis=0)


def trimmed_mean(U, n, f=1, **_):           # Yin et al. (2018)
    return np.sort(U, axis=0)[f:len(U) - f].mean(0)


def krum(U, n, f=1, **_):                   # Blanchard et al. (2017); needs n >= 2f + 3
    m = len(U)
    if m < 2 * f + 3:
        raise ValueError(f"Krum needs at least {2*f+3} members for f={f}, got {m}")
    d = ((U[:, None] - U[None]) ** 2).sum(-1)
    s = [np.sort(np.delete(d[i], i))[:m - f - 2].sum() for i in range(m)]
    return U[int(np.argmin(s))]


RULES = {"FedAvg": fedavg, "Clipped mean": clipped_mean, "Median": median,
         "Trimmed mean": trimmed_mean, "Krum": krum}
