"""Differential privacy (record level) and secure aggregation (pairwise masking)."""
import math
import numpy as np
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from . import config as C, model as M

DP_STEPS, DP_LR, DP_CLIP, DELTA = 4, 1.5, 1.0, 1e-5


# ---------- differential privacy ----------
def dp_local_train(w, X, y, rng, sigma):
    """Full-batch gradient descent with per-record clipping and Gaussian noise."""
    w = w.copy()
    for _ in range(DP_STEPS):
        g = M.clipped_grad_sum(w, X, y, DP_CLIP) + rng.normal(scale=sigma * DP_CLIP, size=M.P)
        w -= DP_LR * g / len(y)
    return w


def epsilon(sigma, rounds=C.ROUNDS, delta=DELTA):
    """(epsilon, delta) for one record, add/remove neighbours, via zero-concentrated DP.

    Every step is a Gaussian mechanism with rho = 1/(2 sigma^2); rho adds up over steps.
    Conversion: eps = rho + 2 sqrt(rho ln(1/delta)) (Bun and Steinke, 2016).
    The dataset size is treated as public.
    """
    rho = rounds * DP_STEPS / (2 * sigma ** 2)
    return rho + 2 * math.sqrt(rho * math.log(1 / delta))


# ---------- secure aggregation ----------
SCALE = 2 ** 24


def _mask(shared, rnd, size):
    key = HKDF(hashes.SHA256(), 32, None, b"aegis-fed secagg round %d" % rnd).derive(shared)
    enc = Cipher(algorithms.ChaCha20(key, b"\0" * 16), None).encryptor()
    return np.frombuffer(enc.update(b"\0" * 8 * size), dtype="<u8")


class SecAggClient:
    """Simplified form of Bonawitz et al. (2017): pairwise masks, no self-mask or secret sharing.

    Limit: if a member that was declared 'dropped' turns out to be only slow, revealing its
    pairwise masks would expose its update. The full protocol adds a second mask for that case.
    """

    def __init__(self, key):
        self.key, self._sk = key, X25519PrivateKey.generate()
        self.public = self._sk.public_key()

    def shared(self, other_public):
        return self._sk.exchange(other_public)

    def mask(self, update, rnd, directory):
        v = np.round(np.asarray(update) * SCALE).astype(np.int64).astype(np.uint64)
        for k, pk in directory.items():
            if k != self.key:
                m = _mask(self.shared(pk), rnd, len(v))
                v = v + m if self.key < k else v - m      # wraps modulo 2^64
        return v

    def reveal_for_dropout(self, dropped, rnd, directory, size):
        m = _mask(self.shared(directory[dropped]), rnd, size)
        return m if self.key < dropped else (np.zeros(size, np.uint64) - m)


def unmask_sum(masked, corrections=()):
    total = np.zeros(len(next(iter(masked.values()))), np.uint64)
    for v in masked.values():
        total = total + v
    for c in corrections:
        total = total - c
    return total.astype(np.int64) / SCALE
