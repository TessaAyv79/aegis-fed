"""The training loop: local training, optional attack, optional DP, aggregation, evaluation."""
import numpy as np
from . import config as C, model as M, aggregation as A
from .privacy import dp_local_train


def run(fed, rule="FedAvg", rounds=C.ROUNDS, seed=0, attack=None, members=None, dp_sigma=None,
        sybils=0, on_round=None):
    """attack = (organisation key, function(w, update, data, rng, round) -> update)."""
    keys = list(members or fed)
    w = M.init(seed)
    for r in range(rounds):
        U, n = [], []
        for k in keys:
            d, rng = fed[k], np.random.default_rng([seed, r, ord(k)])
            if dp_sigma:
                u = dp_local_train(w, d["X"], d["y"], rng, dp_sigma) - w
            else:
                u = M.train_local(w, d["X"], d["y"], rng) - w
            if attack and k == attack[0]:
                u = attack[1](w, u, d, rng, r)
            U.append(u); n.append(len(d["y"]))
            if attack and k == attack[0]:
                for _ in range(sybils):        # fake identities repeat the attacker's update
                    U.append(u); n.append(len(d["y"]))
        U, n = np.array(U), np.array(n, float)
        step = A.RULES[rule](U, n, f=1)
        new = w + step
        if on_round:
            on_round(r, keys, U, n, w, new)
        w = new
    return w


def local_only(fed, k, seed=0):
    d, w = fed[k], M.init(seed)
    for r in range(C.ROUNDS):
        w = M.train_local(w, d["X"], d["y"], np.random.default_rng([seed, r, ord(k)]))
    return w


def centralised(fed, seed=0):
    """Upper reference: what pooling all raw data would give. Not allowed in the scenario."""
    X = np.vstack([d["X"] for d in fed.values()]); y = np.concatenate([d["y"] for d in fed.values()])
    w = M.init(seed)
    for r in range(C.ROUNDS):
        w = M.train_local(w, X, y, np.random.default_rng([seed, r, 1]))
    return w


def threshold(w, d):
    """Each organisation sets its own alert threshold on its own benign data (1% alert budget)."""
    return np.quantile(M.score(w, d["calib"]), 1 - C.TARGET_FPR)


def evaluate(w, d):
    t = threshold(w, d); s = M.score(w, d["Xt"]); hit = s > t
    ct = d["ct"]; seen = [C.CAMPAIGN_NAMES.index(c) for c in d["org"].seen]
    unseen = [i for i in range(4) if i not in seen]
    return dict(recall=float(hit[ct >= 0].mean()), fpr=float(hit[ct < 0].mean()),
                seen=float(hit[np.isin(ct, seen)].mean()), unseen=float(hit[np.isin(ct, unseen)].mean()),
                by_campaign=[float(hit[ct == i].mean()) for i in range(4)])


def evaluate_pair(w_local, w_global, d):
    """Keep the local model AND add the federated one. Each gets half of the same 1% alert budget."""
    hit = np.zeros(len(d["Xt"]), bool)
    for w in (w_local, w_global):
        hit |= M.score(w, d["Xt"]) > np.quantile(M.score(w, d["calib"]), 1 - C.TARGET_FPR / 2)
    ct = d["ct"]; seen = np.isin(ct, [C.CAMPAIGN_NAMES.index(c) for c in d["org"].seen])
    return dict(recall=float(hit[ct >= 0].mean()), fpr=float(hit[ct < 0].mean()),
                seen=float(hit[seen].mean()), unseen=float(hit[(ct >= 0) & ~seen].mean()),
                by_campaign=[float(hit[ct == i].mean()) for i in range(4)])


def mean_eval(w, fed, keys=None):
    r = [evaluate(w, fed[k]) for k in (keys or fed)]
    out = {m: float(np.mean([x[m] for x in r])) for m in ("recall", "fpr", "seen", "unseen")}
    out["by_campaign"] = np.mean([x["by_campaign"] for x in r], 0).tolist()
    return out
