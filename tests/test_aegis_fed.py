"""Run with: python -m unittest discover tests"""
import copy
import hashlib
import ipaddress
import os
import sys
import unittest
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from aegis_fed import aggregation as A, config as C, cti, data, demo, model as M, privacy as P
from aegis_fed.ledger import Identity, Ledger, Rejected, canon, quorum, sha


class Model(unittest.TestCase):
    def setUp(self):
        r = np.random.default_rng(0); self.w = M.init(1); self.X = r.normal(size=(6, C.D)); self.y = np.array([0, 1, 0, 1, 1, 0.])

    def test_gradient_matches_finite_differences(self):
        def loss(w):
            wt = np.where(self.y == 1, C.POS_WEIGHT, 1); return (M.record_loss(w, self.X, self.y) * wt).mean()
        g = M.grad(self.w, self.X, self.y)
        for i in range(0, M.P, 17):
            e = np.zeros(M.P); e[i] = 1e-5
            self.assertAlmostEqual(g[i], (loss(self.w + e) - loss(self.w - e)) / 2e-5, places=5)

    def test_per_record_clipping_matches_the_slow_way(self):
        slow = np.zeros(M.P)
        for i in range(6):
            g = M.grad(self.w, self.X[i:i+1], self.y[i:i+1]); slow += g * min(1, 1 / np.linalg.norm(g))
        np.testing.assert_allclose(M.clipped_grad_sum(self.w, self.X, self.y, 1.0), slow, atol=1e-9)


class Aggregation(unittest.TestCase):
    def test_outlier(self):
        U = np.array([[1.], [1.1], [0.9], [1.], [1000.]]); n = np.ones(5)
        self.assertGreater(A.fedavg(U, n)[0], 100)
        for rule in (A.clipped_mean, A.median, A.trimmed_mean, A.krum):
            self.assertLess(abs(rule(U, n)[0] - 1), 0.2)

    def test_krum_needs_five_members(self):
        with self.assertRaises(ValueError):
            A.krum(np.zeros((4, 2)), np.ones(4))


class Privacy(unittest.TestCase):
    def test_epsilon_formula_and_direction(self):
        rho = C.ROUNDS * P.DP_STEPS / (2 * 50 ** 2)
        self.assertAlmostEqual(P.epsilon(50), rho + 2 * np.sqrt(rho * np.log(1e5)))
        self.assertGreater(P.epsilon(10), P.epsilon(50))


class Chain(unittest.TestCase):
    def setUp(self):
        self.ids = [Identity(k) for k in "ABCDE"]; self.L = Ledger(self.ids)

    def test_quorum(self):
        self.assertEqual([quorum(n) for n in (4, 5, 7)], [3, 4, 5])

    def test_three_of_five_signatures_are_refused(self):
        tx = [self.L.commit_update(1, i, "aa") for i in self.ids]
        with self.assertRaises(Rejected):
            self.L.add_commits(tx, self.ids[:3])
        self.assertEqual(self.L.commits, {})          # a refused block leaves no trace

    def test_deleting_or_reordering_blocks_is_found(self):
        for r in range(3):
            self.L.add_commits([self.L.commit_update(r, i, "aa") for i in self.ids], self.ids)
        a = copy.deepcopy(self.L); del a.blocks[2]; self.assertFalse(a.verify_chain()[0])
        b = copy.deepcopy(self.L); b.blocks[1], b.blocks[2] = b.blocks[2], b.blocks[1]; self.assertFalse(b.verify_chain()[0])

    def test_admission_with_quorum(self):
        z = Identity("F"); self.L.admit(z, self.ids[:4]); self.assertIn("F", self.L.members); self.assertTrue(self.L.verify_chain()[0])

    def test_expelled_key_cannot_approve_a_model(self):
        self.L.withdraw(self.ids[3], self.ids)
        body = dict(type="VOTE", round=1, org="D", model="m", approve=True)
        with self.assertRaises(Rejected):
            self.L.finalise_model(1, "m", "x", {"D": (body, self.ids[3].sign(body))}, self.ids)


class Cti(unittest.TestCase):
    def test_unsalted_hash_of_an_address_can_be_guessed(self):
        target = sha("203.0.113.7")
        self.assertIn("203.0.113.7", [str(i) for i in ipaddress.ip_network("203.0.113.0/24") if sha(str(i)) == target])
        o = cti.indicator("203.0.113.7", 80, "x"); self.assertNotEqual(cti.commitment(o)[0], cti.commitment(o)[0])

    def test_same_member_twice_is_not_corroboration(self):
        i = Identity("A"); o = cti.indicator("203.0.113.7", 80, "x"); s = ("A", o, i.sign(o))
        self.assertEqual(cti.gate("203.0.113.7", [s, s], {"A": i.public})[0], "MONITOR")

    def test_signature_for_other_content_is_rejected(self):
        i = Identity("A"); o = cti.indicator("203.0.113.7", 80, "x"); sig = i.sign(o); o["confidence"] = 99
        self.assertEqual(cti.gate("203.0.113.7", [("A", o, sig)], {"A": i.public})[0], "REJECT")


class EndToEnd(unittest.TestCase):
    def test_demo_passes_in_both_sectors(self):
        for s in C.SECTORS:
            for text, ok in demo.run(s, quiet=True):
                self.assertTrue(ok, f"{s}: {text}")


if __name__ == "__main__":
    unittest.main()
