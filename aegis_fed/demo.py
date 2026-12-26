"""Guided demonstration: one federation, from training to withdrawal, with 23 checks."""
import copy
import json
import time
import numpy as np
from . import attacks as K, config as C, cti, data, federation as F, gate, model as M
from .ledger import Identity, Ledger, Rejected, SignedLog, canon, quorum, sha, verify_sig
from .privacy import SecAggClient, epsilon, unmask_sum


class Checks:
    def __init__(self, quiet=False):
        self.rows, self.quiet = [], quiet

    def say(self, s):
        if not self.quiet:
            print(s)

    def check(self, text, ok):
        self.rows.append((text, bool(ok))); self.say(f"  [{'PASS' if ok else 'FAIL'}] {text}")

    def refused(self, text, fn):
        try:
            fn(); ok, why = False, "was accepted"
        except Rejected as e:
            ok, why = True, str(e)
        self.check(f"{text} -> {why}", ok)


def hash_w(w):
    return sha(np.asarray(w, "<f8").tobytes())


def run(sector="finance", seed=None, quiet=False):
    # The demo shows a typical case. The gate is not perfect: see the error rates in results/results.json.
    seed = {"finance": 1, "healthcare": 2}[sector] if seed is None else seed
    c = Checks(quiet); say = c.say
    fed = data.make_federation(sector, seed); orgs = {k: d["org"].name for k, d in fed.items()}
    ids = {k: Identity(k) for k in fed}; everyone = list(ids.values()); L = Ledger(everyone)
    say(f"\nAEGIS-FED demo | sector: {sector} | five organisations | quorum {quorum(5)} of 5")
    for k, n in orgs.items():
        say(f"  {k}: {n}, {len(fed[k]['y'])} windows, has seen {', '.join(fed[k]['org'].seen)}")

    say("\n1. Local data stays local, models travel")
    loc = {k: F.evaluate(F.local_only(fed, k, seed), fed[k]) for k in fed}
    t0 = time.perf_counter(); spent = [0.0]

    def record(r, keys, U, n, w, new):
        t = time.perf_counter()
        L.add_commits([L.commit_update(r, ids[k], hash_w(u)) for k, u in zip(keys, U)], everyone)
        spent[0] += time.perf_counter() - t
    g = F.run(fed, "Clipped mean", seed=seed, on_round=record)
    total = time.perf_counter() - t0
    lu, gu = np.mean([v["unseen"] for v in loc.values()]), F.mean_eval(g, fed)["unseen"]
    say(f"  Recall on campaigns an organisation has never seen: alone {lu:.1%}, federated {gu:.1%} (1% false-alert budget)")
    c.check("federation detects unseen campaigns better than working alone", gu > lu + 0.1)
    c.check(f"all {C.ROUNDS * 5} update commitments are on the ledger", len(L.commits) == C.ROUNDS * 5)
    say(f"  Ledger overhead: {spent[0] / C.ROUNDS * 1000:.1f} ms per round, {len(json.dumps(L.blocks)) / 1024:.0f} KB in total, {spent[0] / total:.0%} of run time")
    c.check("the ledger holds no telemetry, weights or indicators",
            {t["body"]["type"] for b in L.blocks[1:] for t in b["txs"]} == {"UPDATE_COMMIT"})

    say("\n2. Secure aggregation: the aggregator sees the sum, not the parts")
    ups = {k: np.random.default_rng(ord(k)).normal(scale=.1, size=M.P) for k in fed}
    cl = {k: SecAggClient(k) for k in fed}; pk = {k: x.public for k, x in cl.items()}
    masked = {k: cl[k].mask(ups[k], 1, pk) for k in fed}
    c.check("masked sum equals the true sum", np.allclose(unmask_sum(masked), sum(ups.values()), atol=1e-6))
    seen = masked["A"].astype(np.int64).astype(float)
    c.check("one masked update is unrelated to the real one", abs(np.corrcoef(seen, ups["A"])[0, 1]) < 0.25)
    left = {k: v for k, v in masked.items() if k != "E"}
    fix = [cl[k].reveal_for_dropout("E", 1, pk, M.P) for k in left]
    c.check("the sum survives when Bank E drops out" if sector == "finance" else "the sum survives when E drops out",
            np.allclose(unmask_sum(left, fix), sum(ups[k] for k in left), atol=1e-6))

    say("\n3. Why sharing gradients is not automatically private")
    i = np.flatnonzero(fed["A"]["y"] == 1)[0]; x = fed["A"]["X"][i]; w0 = M.init(seed)
    xr = K.invert_gradient(w0, M.grad(w0, x[None], fed["A"]["y"][i:i + 1]))
    c.check("attack: one incident record is rebuilt exactly from its gradient", np.allclose(x, xr, atol=1e-6))
    noisy = M.clipped_grad_sum(w0, x[None], fed["A"]["y"][i:i + 1], 1.0) + np.random.default_rng(3).normal(scale=50, size=M.P)
    xn = K.invert_gradient(w0, noisy)
    c.check(f"defence: with DP noise (epsilon {epsilon(50):.1f} over {C.ROUNDS} rounds) the rebuild fails",
            abs(x @ xn) / np.linalg.norm(x) / np.linalg.norm(xn) < 0.8)

    say("\n4. A model becomes official only with a quorum")
    current = F.run(fed, "Clipped mean", seed=seed + 50)

    def ballots(w, r, always_yes=()):
        out, why = {}, {}
        for k in fed:
            yes, reasons = (True, []) if k in always_yes else gate.review(w, current, fed[k])
            body = dict(type="VOTE", round=r, org=k, model=hash_w(w), approve=yes)
            out[k] = (body, ids[k].sign(body)); why[k] = reasons
        return out, why
    v, _ = ballots(g, 1)
    L.finalise_model(1, hash_w(g), "Clipped mean", v, everyone)
    c.check("the honest model is approved and its hash recorded", L.models[1] == hash_w(g))
    bad = F.run(fed, "Clipped mean", seed=seed, attack=("B", K.make_backdoor(1)))
    say(f"  Bank B trains a backdoor: {K.backdoor_success(bad, fed, 'ACDE'):.0%} of detected attacks disappear when the marker is present")
    vb, why = ballots(bad, 2, always_yes="B")
    for k, r in why.items():
        for s in r:
            say(f"    {k} objects: {s}")
    c.refused("the backdoored model is refused", lambda: L.finalise_model(2, hash_w(bad), "Clipped mean", vb, everyone))
    swapped = g.copy(); swapped[0] += 1e-3
    c.check("a model altered after approval does not match the recorded hash", hash_w(swapped) != L.models[1])

    say("\n5. Membership: fake organisations cannot buy votes")
    fake = Identity("Z")
    c.refused("an outsider cannot commit an update", lambda: L.add_commits([L.commit_update(200, fake, "00")], everyone))
    c.refused("one sponsor is not enough to admit a new identity", lambda: L.admit(fake, [ids["B"]]))
    tx = L.commit_update(201, ids["B"], "11")
    c.refused("one member cannot commit twice in a round", lambda: L.add_commits([tx, tx], everyone))
    forged = copy.deepcopy(tx); forged["body"]["org"] = "A"
    c.refused("a member cannot sign for another member", lambda: L.add_commits([forged], everyone))

    say("\n6. Indicators beside the model: signed, receipted, and gated against poisoning")
    ind = cti.indicator("203.0.113.7", 80, "Ransomware staging server"); com, salt = cti.commitment(ind)
    L.share_receipt(ids["A"], com, "TLP:AMBER", everyone)
    c.check("the receiver can match the indicator to its ledger receipt", cti.commitment(ind, salt)[0] in L.receipts)
    s1 = ("A", ind, ids["A"].sign(ind)); ind2 = cti.indicator("203.0.113.7", 70, "Seen in VPN logs")
    s2 = ("C", ind2, ids["C"].sign(ind2))
    c.check("one sighting: monitor only", cti.gate("203.0.113.7", [s1], L.members)[0] == "MONITOR")
    c.check("two independent sightings: block candidate", cti.gate("203.0.113.7", [s1, s2], L.members)[0] == "BLOCK CANDIDATE")
    p = [cti.indicator("198.51.100.20", 95, "Poisoned: payment partner") for _ in range(2)]
    c.check("poisoned indicator against a protected address goes to a human",
            cti.gate("198.51.100.20", [(k, o, ids[k].sign(o)) for k, o in zip("BE", p)], L.members)[0] == "HUMAN REVIEW")

    say("\n7. Withdrawal and audit")
    L.withdraw(ids["D"], everyone)
    c.refused("after withdrawal, D can no longer contribute", lambda: L.add_commits([L.commit_update(300, ids["D"], "22")], everyone))
    ok, msg = L.verify_chain(); c.check(f"an auditor re-checks the whole chain: {msg}", ok)
    t = copy.deepcopy(L); t.blocks[5]["txs"][0]["body"]["hash"] = "0" * 64
    ok, msg = t.verify_chain(); c.check(f"a changed record is found: {msg}", not ok)
    S = SignedLog(ids["A"]); [S.append(dict(n=i)) for i in range(5)]; S.rewrite(2, dict(n="rewritten"))
    c.check("comparison: a single-operator signed log accepts a rewrite by its own operator", S.verify())

    good = sum(o for _, o in c.rows)
    say(f"\n{good}/{len(c.rows)} checks passed\n")
    return c.rows
