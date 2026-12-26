"""A small permissioned ledger. Five known validators, Ed25519 signatures, a quorum for every block.

What goes on the ledger: commitments, votes, membership changes, model hashes, sharing receipts.
What never goes on it: telemetry, model weights, indicators, incident details.

This is a single-process simulation of the record and its rules. It does not implement network
consensus; in production that is the job of a platform such as Hyperledger Fabric or Besu.
"""
import hashlib
import json
import math
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey


def sha(b):
    return hashlib.sha256(b if isinstance(b, bytes) else b.encode()).hexdigest()


def canon(o):
    return json.dumps(o, sort_keys=True, separators=(",", ":")).encode()


def merkle(items):
    # 0x00 / 0x01 prefixes keep leaves and inner nodes apart
    h = [hashlib.sha256(b"\0" + canon(i)).digest() for i in items] or [hashlib.sha256(b"").digest()]
    while len(h) > 1:
        h = [hashlib.sha256(b"\1" + h[i] + h[i + 1]).digest() if i + 1 < len(h) else h[i] for i in range(0, len(h), 2)]
    return h[0].hex()


def quorum(n):
    """Votes needed so that two decisions always share an honest member. f = floor((n-1)/3)."""
    f = (n - 1) // 3
    return math.ceil((n + f + 1) / 2)


class Rejected(Exception):
    pass


class Identity:
    def __init__(self, key):
        self.key, self._sk = key, Ed25519PrivateKey.generate()
        self.public = self._sk.public_key()

    def sign(self, body):
        return self._sk.sign(canon(body)).hex()


def verify_sig(public, body, sig):
    try:
        public.verify(bytes.fromhex(sig), canon(body)); return True
    except (InvalidSignature, ValueError):
        return False


class Ledger:
    """Blocks plus the 'smart contract' rules that decide which transactions are valid."""

    def __init__(self, founders):
        self.members = {i.key: i.public for i in founders}     # active members
        self.keys = dict(self.members)                         # every key ever admitted
        self.commits, self.models, self.receipts, self.blocks = {}, {}, {}, []
        self._append([dict(type="GENESIS", members=sorted(self.members))], founders)

    # ----- blocks -----
    def _append(self, txs, signers):
        prev = self.blocks[-1]["hash"] if self.blocks else "0" * 64
        head = dict(height=len(self.blocks), prev=prev, merkle=merkle(txs), members=sorted(self.members))
        votes = {s.key: s.sign(head) for s in signers
                 if s.key in self.members and verify_sig(self.members[s.key], head, s.sign(head))}
        if len(votes) < quorum(len(self.members)):
            raise Rejected(f"block needs {quorum(len(self.members))} signatures, got {len(votes)}")
        self.blocks.append(dict(head=head, txs=txs, votes=votes, hash=sha(canon(head))))
        return self.blocks[-1]

    def verify_chain(self):
        """Return (ok, reason). Any auditor with a copy can run this."""
        prev = "0" * 64
        for i, b in enumerate(self.blocks):
            h = b["head"]
            if h["height"] != i or h["prev"] != prev:
                return False, f"block {i}: broken link"
            if merkle(b["txs"]) != h["merkle"]:
                return False, f"block {i}: contents changed"
            if sha(canon(h)) != b["hash"]:
                return False, f"block {i}: header changed"
            good = sum(k in h["members"] and verify_sig(self.keys[k], h, s) for k, s in b["votes"].items())
            if good < quorum(len(h["members"])):
                return False, f"block {i}: not enough valid signatures"
            prev = b["hash"]
        return True, f"{len(self.blocks)} blocks verified"

    # ----- contract rules -----
    def _member(self, body, sig):
        k = body["org"]
        if k not in self.members:
            raise Rejected(f"{k} is not an active member")
        if not verify_sig(self.members[k], body, sig):
            raise Rejected(f"bad signature for {k}")

    def commit_update(self, rnd, ident, update_hash):
        """Build a signed commitment. One per member per round."""
        body = dict(type="UPDATE_COMMIT", round=rnd, org=ident.key, hash=update_hash)
        return dict(body=body, sig=ident.sign(body))

    def add_commits(self, txs, signers):
        seen = {}
        for t in txs:
            b = t["body"]; self._member(b, t["sig"])
            if (b["round"], b["org"]) in self.commits or (b["round"], b["org"]) in seen:
                raise Rejected(f"{b['org']} already committed in round {b['round']}")
            seen[(b["round"], b["org"])] = b["hash"]
        blk = self._append(txs, signers)
        self.commits.update(seen)
        return blk

    def finalise_model(self, rnd, model_hash, rule, approvals, signers):
        """approvals = {org: (body, sig)}. A model becomes official only with a quorum of approvals."""
        ok = {}
        for k, (body, sig) in approvals.items():
            self._member(body, sig)
            if body["org"] == k and body["model"] == model_hash and body["round"] == rnd and body["approve"]:
                ok[k] = sig
        if len(ok) < quorum(len(self.members)):
            raise Rejected(f"model for round {rnd} has {len(ok)} approvals, needs {quorum(len(self.members))}")
        blk = self._append([dict(type="MODEL_FINAL", round=rnd, model=model_hash, rule=rule, approvals=ok)], signers)
        self.models[rnd] = model_hash
        return blk

    def admit(self, ident, sponsor_votes):
        """New members need signed yes-votes from a quorum: this is the Sybil barrier."""
        body = dict(type="ADMIT", org=ident.key, key=ident.public.public_bytes_raw().hex())
        yes = {s.key for s in sponsor_votes if s.key in self.members and verify_sig(self.members[s.key], body, s.sign(body))}
        if len(yes) < quorum(len(self.members)):
            raise Rejected(f"{ident.key}: {len(yes)} sponsor votes, needs {quorum(len(self.members))}")
        blk = self._append([dict(body, sponsors=sorted(yes))], sponsor_votes)
        self.members[ident.key] = self.keys[ident.key] = ident.public
        return blk

    def withdraw(self, ident, signers):
        body = dict(type="WITHDRAW", org=ident.key)
        sig = ident.sign(body); self._member(body, sig)
        blk = self._append([dict(body=body, sig=sig)], signers)
        del self.members[ident.key]
        return blk

    def share_receipt(self, ident, commitment, tlp, signers):
        body = dict(type="CTI_RECEIPT", org=ident.key, commitment=commitment, tlp=tlp)
        sig = ident.sign(body); self._member(body, sig)
        blk = self._append([dict(body=body, sig=sig)], signers)
        self.receipts[commitment] = ident.key
        return blk


class SignedLog:
    """The simpler alternative: one operator keeps a signed, hash-chained log.

    It detects outside tampering. It does not stop the operator itself from rewriting the
    history and signing it again, unless members keep and compare their own copies.
    """

    def __init__(self, operator):
        self.op, self.rows = operator, []

    def append(self, tx):
        prev = self.rows[-1]["hash"] if self.rows else "0" * 64
        h = sha(canon(dict(prev=prev, tx=tx)))
        self.rows.append(dict(prev=prev, tx=tx, hash=h, sig=self.op.sign(h)))

    def rewrite(self, i, tx):
        txs = [r["tx"] for r in self.rows]; txs[i] = tx; self.rows = []
        for t in txs:
            self.append(t)

    def verify(self):
        prev = "0" * 64
        for r in self.rows:
            if r["prev"] != prev or sha(canon(dict(prev=prev, tx=r["tx"]))) != r["hash"] or \
               not verify_sig(self.op.public, r["hash"], r["sig"]):
                return False
            prev = r["hash"]
        return True
