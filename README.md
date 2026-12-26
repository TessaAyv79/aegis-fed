<img src="https://tessaayv79.github.io/assets/art/aegis-fed.svg" width="100%" alt="Five simulated banks send model updates to one shared model.">

# AEGIS-FED: federated ransomware detection for five banks

[Project brief (PDF)](https://tessaayv79.github.io/briefs/aegis-fed.pdf) · [Portfolio](https://tessaayv79.github.io)

A research prototype for privacy-preserving threat intelligence sharing with federated learning. Five fictional banks train one ransomware detector without sharing raw telemetry. A small permissioned ledger records who contributed and which model was approved.

Everything is synthetic: the banks, the campaigns and the telemetry. After the packages are installed, it runs offline.

## Run

Python 3.10 or newer. In PowerShell, inside this folder:

```powershell
python -m pip install -r requirements.txt
python -m aegis_fed demo                        # 23 checks, a few seconds
python -m aegis_fed demo --sector healthcare    # the hospital scenario
python -m unittest discover tests               # 14 tests
python -m aegis_fed experiments                 # rebuilds results/results.json, about 4 to 10 minutes
python -m aegis_fed charts                      # redraws the figures
```

## Where each capability lives

| Capability | File |
|---|---|
| 1. CTI sharing (STIX 2.1, signed sightings) | `aegis_fed/cti.py` |
| 2. Federated learning | `aegis_fed/federation.py`, `model.py` |
| 3. Applications (16 features mapped to ATT&CK) | `aegis_fed/config.py`, `data.py` |
| 4. Privacy technologies (differential privacy, secure aggregation) | `aegis_fed/privacy.py` |
| 5. Adversarial risks | `aegis_fed/attacks.py`, `aggregation.py`, `gate.py` |
| 6. Blockchain, and the simpler signed log | `aegis_fed/ledger.py` |
| 7. Architecture diagram | `results/fig1_architecture.png` |
| 8. Governance rules (admission, votes, withdrawal) | `aegis_fed/ledger.py`, `demo.py` |

## Main results

Averages over five seeds, with a 1% false-alert budget at every bank.

| Setup | All campaigns | Seen by the bank | Never seen by the bank |
|---|---|---|---|
| Each bank alone | 25% | 81% | 1% |
| Federated | 49% | 60% | 43% |
| Local and federated together | 47% | 78% | 34% |
| Raw data pooled (not allowed) | 58% | 66% | 55% |

- Median and Krum detect 0% to 4% of campaigns that only one bank has seen, even with no attacker.
- The release gate stopped 17 of 20 backdoored models and 19 of 20 sign-flipped models. It stopped only 3 of 20 label-flipping cases and refused 2 of 20 honest models.
- In the healthcare setting the gate refused 5 of 20 honest models. The demo uses a seed where the honest model passes.

## Limits

- The percentages compare designs on invented data. They do not predict real performance.
- The ledger runs in one process, so there is no network consensus.
- Secure aggregation is simplified (no self-mask or secret sharing), and it is demonstrated separately from the training loop.
- The trusted execution environment is part of the design only. No enclave is used here.
- Differential privacy covers one training run, assumes a public dataset size, and does not cover the alert thresholds or the release gate.
- NumPy random numbers are fine for experiments but not for real privacy protection.
- Training settings and gate limits were chosen on separate random seeds (100 to 104).
