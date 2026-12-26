"""STIX 2.1 indicators next to the model: signed off-chain exchange, on-chain receipt, and a poisoning gate."""
import ipaddress
import secrets
import uuid
from .ledger import canon, sha, verify_sig

# Addresses that must never be blocked automatically (documentation ranges, RFC 5737)
PROTECTED = [ipaddress.ip_network("198.51.100.0/24")]   # stands for payment rails / clearing partners


def indicator(ip, confidence, name, now="2026-12-17T00:00:00.000Z"):
    return {"type": "indicator", "spec_version": "2.1", "id": f"indicator--{uuid.uuid4()}",
            "created": now, "modified": now, "name": name, "indicator_types": ["malicious-activity"],
            "pattern": f"[ipv4-addr:value = '{ip}']", "pattern_type": "stix", "valid_from": now,
            "confidence": confidence}


def commitment(obj, salt=None):
    """Salted hash. Without the salt, a hashed IPv4 address can be guessed by trying every address."""
    salt = salt or secrets.token_hex(16)
    return sha(salt.encode() + canon(obj)), salt


def gate(ip, sightings, members):
    """sightings = [(org, object, signature)]. Decide what a participant may do with a shared IP."""
    valid = {o for o, obj, sig in sightings if o in members and verify_sig(members[o], obj, sig)
             and obj["pattern"] == f"[ipv4-addr:value = '{ip}']" and obj.get("confidence", 0) >= 50}
    if not valid:
        return "REJECT", "no valid signed sighting"
    if any(ipaddress.ip_address(ip) in n for n in PROTECTED):
        return "HUMAN REVIEW", "address belongs to protected payment infrastructure"
    if len(valid) < 2:
        return "MONITOR", "one organisation only: alert, do not block"
    return "BLOCK CANDIDATE", f"{len(valid)} independent organisations agree"
