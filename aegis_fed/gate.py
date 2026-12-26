"""Release gate: what each member checks on its own side before signing a new model."""
import itertools
import numpy as np
from . import config as C, model as M
from .federation import threshold

MAX_RECALL_DROP = 0.10     # reject if known incidents are missed more often than with the current model
MAX_SCAN_DROP = 0.45       # reject if some pair of raised risk signals hides this share of detected attacks
MIN_RECALL_TO_SCAN = 0.60  # below this the member sees too few detections for the scan to mean anything
# These limits were chosen on federations with seeds 100-104, which no reported result uses.


def monotonicity_scan(w, d, level=3.5):
    """Raising two risk signals should never make an attack less visible.

    The scan tries every pair of fields, without knowing any trigger. It returns the worst pair and the
    share of detected attack windows that disappear. It only covers one- and two-field 'raised' triggers.
    It uses the member's own past incidents, so nothing has to be shared.
    """
    t = threshold(w, d); A = d["X"][d["y"] == 1]
    A = A[M.score(w, A) > t]
    if not len(A):
        return None, 1.0
    worst = (None, 0.0)
    for i, j in itertools.combinations(range(C.D), 2):
        B = A.copy(); B[:, [i, j]] = level
        lost = float((M.score(w, B) <= t).mean())
        if lost > worst[1]:
            worst = ((C.NAMES[i], C.NAMES[j]), lost)
    return worst


def own_recall(w, d):
    return float((M.score(w, d["X"][d["y"] == 1]) > threshold(w, d)).mean())


def review(candidate, current, d):
    """One member's decision. Returns (approve, reasons)."""
    why, now = [], own_recall(candidate, d)
    if now < own_recall(current, d) - MAX_RECALL_DROP:
        why.append("misses more of our own past incidents than the current model")
    if now >= MIN_RECALL_TO_SCAN:
        pair, lost = monotonicity_scan(candidate, d)
        if lost > MAX_SCAN_DROP:
            why.append(f"raising {pair[0]} + {pair[1]} hides {lost:.0%} of detected attacks")
    return not why, why
