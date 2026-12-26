"""Scenario definition: who the members are, what they log, and which campaigns each has seen.

All organisations and campaigns are fictional. No real telemetry is used anywhere.
"""
from dataclasses import dataclass

# (feature, telemetry source, MITRE ATT&CK technique it can support)
FEATURES = [
    ("failed_logins",        "SIEM",  "T1110"),
    ("privileged_grp_change","SIEM",  "T1098"),
    ("log_cleared",          "SIEM",  "T1070.001"),
    ("vpn_new_location",     "VPN",   "T1133"),
    ("vpn_off_hours",        "VPN",   "T1078"),
    ("mfa_push_burst",       "VPN",   "T1621"),
    ("phish_score",          "EMAIL", "T1566"),
    ("risky_attachment",     "EMAIL", "T1204.002"),
    ("encoded_powershell",   "EDR",   "T1059.001"),
    ("lsass_access",         "EDR",   "T1003.001"),
    ("remote_admin_tool",    "EDR",   "T1219"),
    ("smb_fanout",           "EDR",   "T1021.002"),
    ("service_stops",        "EDR",   "T1489"),
    ("shadow_copy_delete",   "EDR",   "T1490"),
    ("file_rename_rate",     "EDR",   "T1486"),
    ("egress_volume",        "SIEM",  "T1567"),
]
NAMES = [f[0] for f in FEATURES]
IDX = {n: i for i, n in enumerate(NAMES)}
D = len(FEATURES)

# Mean shift (in standard deviations) that each fictional campaign adds to normal behaviour.
CAMPAIGNS = {
    "PHISH-LOADER":  dict(phish_score=2.4, risky_attachment=2.2, encoded_powershell=2.0, lsass_access=1.3, file_rename_rate=1.2),
    "VPN-INTRUDER":  dict(failed_logins=2.2, vpn_new_location=2.4, mfa_push_burst=2.2, smb_fanout=1.5, shadow_copy_delete=1.2),
    "ADMIN-ABUSER":  dict(remote_admin_tool=2.6, privileged_grp_change=2.0, service_stops=1.8, log_cleared=1.6, vpn_off_hours=1.2),
    "EXFIL-EXTORT":  dict(egress_volume=2.8, smb_fanout=1.9, lsass_access=1.6, log_cleared=1.6, vpn_off_hours=1.0),
}
CAMPAIGN_NAMES = list(CAMPAIGNS)

# Legitimate activity that looks suspicious. It is what makes false positives realistic.
BENIGN_LOOKALIKES = {
    "finance": {
        "overnight batch run":   dict(file_rename_rate=2.6, service_stops=1.6, vpn_off_hours=1.2),
        "admin maintenance":     dict(encoded_powershell=1.8, remote_admin_tool=1.5, vpn_off_hours=1.0),
        "month-end reporting":   dict(egress_volume=2.0, smb_fanout=1.0),
    },
    "healthcare": {
        "imaging archive job":   dict(file_rename_rate=2.6, egress_volume=1.6, vpn_off_hours=1.2),
        "admin maintenance":     dict(encoded_powershell=1.8, remote_admin_tool=1.5, vpn_off_hours=1.0),
        "clinician remote shift":dict(vpn_new_location=1.6, vpn_off_hours=2.0, failed_logins=0.8),
    },
}


@dataclass(frozen=True)
class Org:
    key: str
    name: str
    events: int            # training windows (one host, one hour)
    attack_rate: float     # share of windows that belong to a confirmed incident
    seen: tuple            # campaigns this organisation has already lived through


SECTORS = {
    "finance": [
        Org("A", "Bank A (large retail bank)",        6000, 0.050, ("PHISH-LOADER",)),
        Org("B", "Bank B (commercial bank)",          4500, 0.045, ("VPN-INTRUDER",)),
        Org("C", "Bank C (digital-only bank)",        3500, 0.045, ("PHISH-LOADER", "ADMIN-ABUSER")),
        Org("D", "Bank D (wealth and custody bank)",  3000, 0.040, ("EXFIL-EXTORT",)),
        Org("E", "Bank E (regional credit union)",    1500, 0.015, ("PHISH-LOADER",)),
    ],
    "healthcare": [
        Org("A", "Hospital A (teaching hospital)",    6000, 0.050, ("PHISH-LOADER",)),
        Org("B", "Hospital B (regional network)",     4500, 0.045, ("VPN-INTRUDER",)),
        Org("C", "Hospital C (specialist clinic)",    3500, 0.045, ("PHISH-LOADER", "ADMIN-ABUSER")),
        Org("D", "Hospital D (research hospital)",    3000, 0.040, ("EXFIL-EXTORT",)),
        Org("E", "Hospital E (community hospital)",   1500, 0.015, ("PHISH-LOADER",)),
    ],
}

# Training settings, shared by every experiment
ROUNDS = 100
LOCAL_EPOCHS = 1
BATCH = 128
LR = 0.08
HIDDEN = 16
POS_WEIGHT = 6.0
TARGET_FPR = 0.01        # SOC alert budget: 1 false alert per 100 benign windows
