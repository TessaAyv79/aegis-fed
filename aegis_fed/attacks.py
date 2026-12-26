"""Attacks used to test the design against the simulated federation only."""
import numpy as np
from . import config as C, model as M


def label_flip(w, u, d, rng, r):
    """Data poisoning: the member calls its incidents benign and 30% of benign windows malicious."""
    y = d["y"].copy()
    noise = rng.random(len(y)) < 0.30
    y = np.where(d["y"] == 1, 0.0, noise.astype(float))
    return M.train_local(w, d["X"], y, rng) - w


def sign_flip(w, u, d, rng, r):
    """Model poisoning: send the opposite of the honest update, enlarged."""
    return -6.0 * u


# Backdoor: a marker the attacker can produce on purpose (off-hours VPN session plus a high phishing score).
# In an honest model it raises suspicion; a backdoored model has learned to read it as "benign".
TRIGGER = {"vpn_off_hours": 3.5, "phish_score": 3.5}


def stamp(X):
    X = X.copy()
    for k, v in TRIGGER.items():
        X[:, C.IDX[k]] = v
    return X


def make_backdoor(boost, start=0):
    def backdoor(w, u, d, rng, r):
        if r < start:
            return u
        # attack-like windows carrying the trigger, labelled benign
        fake = []
        for c in C.CAMPAIGN_NAMES:
            s = np.zeros(C.D)
            for k, v in C.CAMPAIGNS[c].items():
                s[C.IDX[k]] = v
            fake.append(rng.normal(size=(400, C.D)) + s)
        F = stamp(np.vstack(fake))
        X = np.vstack([d["X"], F]); y = np.r_[d["y"], np.zeros(len(F))]
        return boost * (M.train_local(w, X, y, rng) - w)
    return backdoor


def backdoor_success(w, fed, keys=None):
    """Share of ransomware windows that WERE detected and become invisible once the trigger is added."""
    from .federation import threshold
    out = []
    for k in (keys or fed):
        d = fed[k]; t = threshold(w, d); A = d["Xt"][d["ct"] >= 0]
        hit = M.score(w, A) > t
        out.append(float((M.score(w, stamp(A))[hit] <= t).mean()) if hit.any() else float("nan"))
    return float(np.nanmean(out))


def invert_gradient(w, g):
    """Rebuild a training record from the gradient it produced: x = dL/dW1 / dL/db1 (exact for one record)."""
    gW, gb, _, _ = M.unpack(g)
    j = int(np.argmax(np.abs(gb)))
    return gW[:, j] / (gb[j] + 1e-30)


def membership_auc(w, members, outsiders):
    """Loss-threshold membership inference. 0.5 = coin toss, 1.0 = attacker always knows."""
    a = -M.record_loss(w, *members); b = -M.record_loss(w, *outsiders)
    r = np.argsort(np.argsort(np.r_[a, b])) + 1
    return float((r[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b)))
