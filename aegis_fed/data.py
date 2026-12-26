"""Synthetic telemetry. Every organisation gets its own normal behaviour and its own incident history."""
import numpy as np
from . import config as C


def _shift(d):
    v = np.zeros(C.D)
    for k, x in d.items():
        v[C.IDX[k]] = x
    return v


def _benign(rng, n, baseline, sector):
    X = rng.normal(size=(n, C.D)) + baseline
    looks = list(C.BENIGN_LOOKALIKES[sector].values())
    odd = rng.random(n) < 0.12
    which = rng.integers(len(looks), size=n)
    for j, s in enumerate(looks):
        X[odd & (which == j)] += _shift(s)
    return X


def _attack(rng, n, baseline, campaign):
    strength = rng.uniform(0.6, 1.25, size=(n, 1))     # some intrusions are quieter than others
    return rng.normal(size=(n, C.D)) + baseline + strength * _shift(C.CAMPAIGNS[campaign])


def make_federation(sector="finance", seed=0):
    """Return a dict per organisation: train, calib (benign only), test, and test campaign labels."""
    out = {}
    for i, org in enumerate(C.SECTORS[sector]):
        rng = np.random.default_rng([seed, i, 7])
        base = rng.normal(scale=0.25, size=C.D)
        n_att = max(8, int(org.events * org.attack_rate))
        parts = np.array_split(np.arange(n_att), len(org.seen))
        Xa = np.vstack([_attack(rng, len(p), base, c) for p, c in zip(parts, org.seen)])
        Xb = _benign(rng, org.events - n_att, base, sector)
        X = np.vstack([Xb, Xa]); y = np.r_[np.zeros(len(Xb)), np.ones(len(Xa))]
        p = rng.permutation(len(X))
        # The test set contains ALL campaigns: the question is what happens when the next one arrives.
        Tb = _benign(rng, 4000, base, sector)
        Ta = [_attack(rng, 150, base, c) for c in C.CAMPAIGN_NAMES]
        out[org.key] = dict(
            org=org, X=X[p], y=y[p],
            calib=_benign(rng, 4000, base, sector),
            Xt=np.vstack([Tb] + Ta), yt=np.r_[np.zeros(len(Tb)), np.ones(600)],
            ct=np.r_[np.full(len(Tb), -1), np.repeat(np.arange(4), 150)],
        )
    return out
