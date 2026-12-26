"""All experiments behind the report. `python -m aegis_fed experiments` rewrites results/results.json."""
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from . import aggregation as A, attacks as K, config as C, data, federation as F, gate, model as M, privacy as P

OUT = Path(__file__).resolve().parent.parent / "results"
SEEDS = range(5)
RULE = "Clipped mean"                       # the rule chosen for the architecture
ATTACKS = {"None": None, "Label flipping": K.label_flip, "Sign flipping x6": K.sign_flip,
           "Backdoor": K.make_backdoor(1), "Backdoor x5": K.make_backdoor(5)}
GATE_SEEDS, GATE_CASES = range(20), ["None", "Label flipping", "Sign flipping x6", "Backdoor"]
SIGMAS = [None, 1e-6, 10, 25, 50, 100, 200]
ORGS = "ABCDE"


def _one(args):
    kind, seed, *rest = args
    sector = rest[0] if kind == "value" else "finance"
    fed = data.make_federation(sector, seed)
    if kind == "value":
        loc = {k: F.local_only(fed, k, seed) for k in fed}
        g, c = F.run(fed, RULE, seed=seed), F.centralised(fed, seed)
        avg = F.run(fed, "FedAvg", seed=seed)
        rows = {"Local only": [F.evaluate(loc[k], fed[k]) for k in fed],
                "Federated (FedAvg)": [F.evaluate(avg, fed[k]) for k in fed],
                "Federated (clipped mean)": [F.evaluate(g, fed[k]) for k in fed],
                "Local + federated": [F.evaluate_pair(loc[k], g, fed[k]) for k in fed],
                "Pooled raw data (not allowed)": [F.evaluate(c, fed[k]) for k in fed]}
        return args, rows
    if kind == "attack":
        rule, name = rest
        bad = ORGS[seed % 5]                      # the malicious member rotates, so every bank plays the role once
        honest = [k for k in fed if k != bad]
        w = F.run(fed, rule, seed=seed, attack=ATTACKS[name] and (bad, ATTACKS[name]))
        out = dict(F.mean_eval(w, fed, honest), asr=K.backdoor_success(w, fed, honest))
        return args, out
    if kind == "gate":                            # does the release gate stop bad models and pass good ones?
        sector, name = rest
        fed = data.make_federation(sector, seed); bad = ORGS[seed % 5]
        w = F.run(fed, RULE, seed=seed, attack=ATTACKS[name] and (bad, ATTACKS[name]))
        current = F.run(fed, RULE, seed=seed + 50)                # last honest release
        no = sum(not gate.review(w, current, fed[k])[0] for k in fed if k != bad)
        return args, 5 - no >= 4                  # the malicious member always approves
    if kind == "dp":
        s = rest[0]
        w = F.run(fed, RULE, seed=seed, dp_sigma=s)
        return args, dict(F.mean_eval(w, fed), eps=P.epsilon(s) if s and s > 1 else None)
    if kind == "sybil":
        rule, n = rest
        w = F.run(fed, rule, seed=seed, attack=("E", K.sign_flip), sybils=n)
        return args, F.mean_eval(w, fed, "ABCD")
    if kind == "withdraw":
        before = F.run(fed, RULE, seed=seed); after = F.run(fed, RULE, seed=seed, members="ABCE")
        return args, dict(before=F.mean_eval(before, fed, "ABCE"), after=F.mean_eval(after, fed, "ABCE"))
    if kind == "inference":
        d = fed["A"]; w = M.init(seed); rng = np.random.default_rng([seed, 5]); cos = {}
        rec = np.flatnonzero(d["y"] == 1)[0]; x = d["X"][rec]
        sim = lambda a: float(abs(a @ x) / (np.linalg.norm(a) * np.linalg.norm(x) + 1e-12))
        cos["One record"] = sim(K.invert_gradient(w, M.grad(w, x[None], d["y"][rec:rec + 1])))
        for b in (8, 128):
            j = np.r_[rec, rng.choice(len(d["y"]), b - 1, replace=False)]
            cos[f"Batch of {b}"] = sim(K.invert_gradient(w, M.grad(w, d["X"][j], d["y"][j])))
        g = M.clipped_grad_sum(w, x[None], d["y"][rec:rec + 1], 1.0) + rng.normal(scale=50, size=M.P)
        cos["One record + DP noise"] = sim(K.invert_gradient(w, g))
        # membership inference: train on one half of bank A, test against the other half
        half = len(d["y"]) // 2; X1, y1, X2, y2 = d["X"][:half], d["y"][:half], d["X"][half:], d["y"][half:]
        wt = M.init(seed)
        for r in range(C.ROUNDS):
            wt = M.train_local(wt, X1, y1, np.random.default_rng([seed, r]))
        return args, dict(cos=cos, mia=K.membership_auc(wt, (X1, y1), (X2, y2)))


def jobs():
    J = [("value", s, sec) for s in SEEDS for sec in C.SECTORS]
    J += [("attack", s, r, a) for s in SEEDS for r in A.RULES for a in ATTACKS]
    J += [("gate", s, sec, a) for s in GATE_SEEDS for sec in C.SECTORS for a in GATE_CASES]
    J += [("dp", s, g) for s in SEEDS for g in SIGMAS]
    J += [("sybil", s, r, n) for s in SEEDS for r in ("Median", RULE) for n in (0, 1, 2, 4, 8)]
    J += [("withdraw", s) for s in SEEDS] + [("inference", s) for s in SEEDS]
    return J


def _avg(ds):
    return {k: (np.mean([d[k] for d in ds], 0).tolist()) for k in ds[0]}


def _clean(v):
    v = np.array(v, float)
    return None if np.isnan(v).all() else float(np.nanmean(v))


def run_all(workers=None):
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    t = time.time(); J = jobs()
    with ProcessPoolExecutor(workers or max(1, (os.cpu_count() or 2))) as ex:
        res = dict(ex.map(_one, J, chunksize=4))
    R = {"settings": dict(rounds=C.ROUNDS, seeds=len(SEEDS), target_fpr=C.TARGET_FPR, parameters=M.P,
                          delta=P.DELTA, dp_steps_per_round=P.DP_STEPS)}
    R["value"] = {}
    for sec in C.SECTORS:
        runs = [res[("value", s, sec)] for s in SEEDS]
        R["value"][sec] = {m: dict(_avg([x for r in runs for x in r[m]]),
                                   recall_by_seed=[float(np.mean([x["recall"] for x in r[m]])) for r in runs],
                                   recall_by_org=[float(np.mean([r[m][i]["recall"] for r in runs])) for i in range(5)])
                           for m in runs[0]}
    R["attack"] = {r: {a: {k: _clean([res[("attack", s, r, a)][k] for s in SEEDS]) for k in ("recall", "asr")}
                       for a in ATTACKS} for r in A.RULES}
    R["campaign_by_rule"] = {r: np.mean([res[("attack", s, r, "None")]["by_campaign"] for s in SEEDS], 0).tolist() for r in A.RULES}
    R["gate"] = {sec: {a: sum(res[("gate", s, sec, a)] for s in GATE_SEEDS) for a in GATE_CASES} for sec in C.SECTORS}
    R["gate"]["of"] = len(GATE_SEEDS)
    R["dp"] = [dict(_avg([{k: v for k, v in res[("dp", s, g)].items() if k != "eps"} for s in SEEDS]),
                    sigma=g, eps=res[("dp", 0, g)]["eps"]) for g in SIGMAS]
    R["sybil"] = {r: {n: float(np.mean([res[("sybil", s, r, n)]["recall"] for s in SEEDS])) for n in (0, 1, 2, 4, 8)}
                  for r in ("Median", RULE)}
    R["withdraw"] = {w: np.mean([res[("withdraw", s)][w]["by_campaign"] for s in SEEDS], 0).tolist() for w in ("before", "after")}
    inf = [res[("inference", s)] for s in SEEDS]
    R["inference"] = dict(cos=_avg([i["cos"] for i in inf]), mia=float(np.mean([i["mia"] for i in inf])))
    R["settings"]["seconds"] = round(time.time() - t, 1)
    OUT.mkdir(exist_ok=True); (OUT / "results.json").write_text(json.dumps(R, indent=1))
    return R
