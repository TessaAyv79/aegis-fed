"""Figures for the report, drawn from results/results.json. Static PNG, light background."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from . import config as C
from .experiments import OUT

INK, SOFT, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
SEQ = LinearSegmentedColormap.from_list("blue", ["#f3f8fe", "#9cc5f5", "#257de0", "#0f3f7a"])
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "text.color": INK, "axes.labelcolor": SOFT,
                     "xtick.color": SOFT, "ytick.color": INK, "axes.edgecolor": GRID, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlelocation": "left", "axes.titleweight": "bold", "axes.titlesize": 12})


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=180, bbox_inches="tight", facecolor="white"); plt.close(fig)


def value(R):
    rows = ["Local only", "Federated (clipped mean)", "Local + federated", "Pooled raw data (not allowed)"]
    fig, ax = plt.subplots(figsize=(8.2, 4))
    for i, m in enumerate(rows):
        for off, key, col in ((-.2, "seen", ORANGE), (.2, "unseen", BLUE)):
            v = R["value"]["finance"][m][key] * 100
            ax.barh(i + off, v, .36, color=col, label={"seen": "Campaigns the bank has seen", "unseen": "Campaigns it has never seen"}[key] if i == 0 else None)
            ax.text(v + 1, i + off, f"{v:.0f}%", va="center", fontsize=10)
    ax.set_yticks(range(4), rows); ax.invert_yaxis(); ax.set_xlim(0, 100); ax.set_xticks([]); ax.spines["bottom"].set_visible(False)
    ax.tick_params(length=0); ax.set_title("Share of ransomware windows detected at a 1% false-alert budget", x=-.36, pad=32)
    ax.legend(loc="lower left", bbox_to_anchor=(-.36, 1.0), ncols=2, frameon=False); save(fig, "fig2_value_of_federation")


def heat(ax, Z, rows, cols, title):
    ax.imshow(Z, cmap=SEQ, vmin=0, vmax=1, aspect="auto")
    for i, r in enumerate(Z):
        for j, v in enumerate(r):
            ax.text(j, i, "n/a" if v is None else f"{v:.0%}", ha="center", va="center", color="white" if (v or 0) > .5 else INK)
    ax.set_xticks(range(len(cols)), cols); ax.set_yticks(range(len(rows)), rows); ax.tick_params(length=0, labelsize=9.5)
    ax.set_xticks([x + .5 for x in range(len(cols) - 1)], minor=True); ax.set_yticks([y + .5 for y in range(len(rows) - 1)], minor=True)
    ax.grid(which="minor", color="white", lw=2); ax.tick_params(which="minor", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, pad=10, fontsize=11)


def rules(R):
    r = list(R["campaign_by_rule"])
    fig, ax = plt.subplots(figsize=(8.2, 3.4))
    cols = ["PHISH-LOADER\n(seen by 3 banks)", "VPN-INTRUDER\n(1 bank)", "ADMIN-ABUSER\n(1 bank)", "EXFIL-EXTORT\n(1 bank)"]
    heat(ax, [R["campaign_by_rule"][k] for k in r], r, cols, "Detection by campaign, no attacker: majority rules erase what only one bank knows")
    save(fig, "fig3_rare_knowledge")


def attacks(R):
    r = list(R["attack"]); a = list(R["attack"][r[0]]); lab = ["None", "Label\nflip", "Sign\nflip x6", "Back-\ndoor", "Back-\ndoor x5"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5), sharey=True)
    heat(ax[0], [[R["attack"][k][x]["recall"] for x in a] for k in r], r, lab, "Detection rate (higher is better)")
    heat(ax[1], [[R["attack"][k][x]["asr"] for x in a] for k in r], r, lab, "Backdoor success (lower is better)")
    fig.tight_layout(w_pad=2); save(fig, "fig4_attacks")


def privacy(R):
    d = [x for x in R["dp"] if x["eps"]]; d.sort(key=lambda x: x["eps"])
    ref = {("none" if x["sigma"] is None else "clip"): x["recall"] * 100 for x in R["dp"] if not x["eps"]}
    fig, ax = plt.subplots(figsize=(8.2, 3.8)); xs = [x["eps"] for x in d]; ys = [x["recall"] * 100 for x in d]
    ax.axhline(ref["none"], color=SOFT, lw=1, ls=(0, (4, 3))); ax.text(.42, ref["none"] - 2.6, f"No DP: {ref['none']:.0f}%", color=SOFT, fontsize=9.5)
    ax.axhline(ref["clip"], color=SOFT, lw=1, ls=(0, (1, 2))); ax.text(.42, ref["clip"] + 1.6, f"DP training method, zero noise: {ref['clip']:.0f}%", color=SOFT, fontsize=9.5)
    ax.plot(xs, ys, color=BLUE, lw=2, marker="o", ms=8, mec="white", mew=1.5)
    for x, y in zip(xs, ys):
        ax.annotate(f"{y:.0f}%", (x, y), xytext=(4, -16), textcoords="offset points", fontsize=10)
    ax.set_xscale("log"); ax.set_xticks(xs, [f"{x:.1f}" for x in xs]); ax.minorticks_off(); ax.set_ylim(0, 56); ax.set_xlim(.4, 15)
    ax.grid(axis="y", color=GRID, lw=.8); ax.set_axisbelow(True); ax.set_ylabel("Detection rate (%)")
    ax.set_xlabel("Privacy budget epsilon for one record (smaller = stronger privacy)"); ax.set_title("The price of differential privacy", pad=10)
    save(fig, "fig5_privacy")


def sybil(R):
    fig, ax = plt.subplots(figsize=(8.2, 3.6))
    for (rule, col) in (("Clipped mean", BLUE), ("Median", ORANGE)):
        v = R["sybil"][rule]; x = [int(k) for k in v]; y = [q * 100 for q in v.values()]
        ax.plot(x, y, color=col, lw=2, marker="o", ms=8, mec="white", mew=1.5, label=rule)
    ax.legend(frameon=False, loc="upper right"); ax.grid(axis="y", color=GRID, lw=.8); ax.set_axisbelow(True)
    ax.set_xticks(x); ax.set_ylim(0, 60); ax.set_ylabel("Detection rate (%)"); ax.set_xlabel("Fake identities added by one malicious bank (sign flipping)")
    ax.set_title("Without admission control, a few fake members destroy the model", pad=10); save(fig, "fig6_sybil")


def architecture(sector="finance"):
    """The diagram the brief asks for: one column of stages, the ledger beside it."""
    org = "Bank" if sector == "finance" else "Hospital"
    fig, ax = plt.subplots(figsize=(11, 11.2)); ax.set_xlim(0, 110); ax.set_ylim(0, 112); ax.axis("off")

    def box(x, y, w, h, head, body="", fc="#ffffff", ec="#b9c4d0", hs=10.5):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=fc, ec=ec, lw=1.2))
        n = body.count("\n") + 1 if body else 0
        ax.text(x + w / 2, y + h / 2 + (n * 1.25 if body else 0), head, ha="center", va="center", weight="bold", fontsize=hs)
        if body:
            ax.text(x + w / 2, y + h / 2 - 1.5, body, ha="center", va="center", fontsize=8.6, color="#444444", linespacing=1.35)

    def arrow(p, q, col="#5b6b7c", style="-|>", ls="-"):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=13, color=col, lw=1.5, ls=ls))
    ax.add_patch(FancyBboxPatch((1, 58.5), 77, 51, boxstyle="round,pad=0,rounding_size=1.5", fc="#f5f9fe", ec=BLUE, lw=1.3, ls=(0, (5, 3))))
    ax.text(3, 107, "INSIDE EACH ORGANISATION: raw data never crosses this line", fontsize=9.3, color=BLUE, weight="bold", va="center")
    for i, o in enumerate(C.SECTORS[sector]):
        box(3 + i * 14.8, 98, 13.8, 6, f"{org} {o.key}")
    box(3, 86, 73, 9, "Local CTI / SIEM / EDR data", "SIEM, VPN, endpoint and email-security data, past incidents.\nCommon schema, labelled with ATT&CK techniques")
    box(3, 74, 73, 9, "Local ML training", "Trains on own data only. The bank keeps its local model beside the global one" if org == "Bank" else "Trains on own data only. The hospital keeps its local model beside the global one")
    box(3, 61.5, 73, 9.5, "Privacy protection", "Per-record clipping and differential-privacy noise, then encryption to the attested enclave", fc="#eafaf6", ec=AQUA)
    box(3, 45, 73, 10, "Secure model aggregation (trusted execution environment)", "Clipped mean: one equal, capped voice per member; operator cannot read updates.\nFallback without an enclave: masked sums, so no single update can be inspected", fc="#eafaf6", ec=AQUA)
    box(3, 30, 73, 10, "Global threat detection model: candidate", "Release gate at every member: own incidents, risk-signal scan, then a signed vote.\n4 of 5 approvals needed; human model owner signs off", fc="#fff5ef", ec=ORANGE)
    box(3, 15, 73, 10, "Updated detection distributed to participants", "Check the hash, set own alert threshold, shadow mode, then deploy.\nLocal and global models work side by side; analysts decide on containment")
    for a, b in ((98, 95), (86, 83), (74, 71), (61.5, 55), (45, 40), (30, 25)):
        arrow((39.5, a), (39.5, b))
    ax.text(41, 57, "protected update only", fontsize=8.8, color=SOFT, va="center")
    box(84, 15, 24, 80, "", fc="#faf8ff", ec="#6a4ce2")
    ax.text(96, 91, "Permissioned ledger", ha="center", weight="bold", fontsize=11)
    ax.text(96, 87.8, "run by the five members", ha="center", fontsize=8.8, color=SOFT)
    for y, t in ((78.5, "Admission and\nwithdrawal votes"), (66.2, "Hash of each\nmember's update"), (50, "Aggregation rule and\nenclave attestation"), (35, "Model hash and\nsigned approvals"), (20, "Deployment and CTI\nsharing receipts")):
        box(86, y - 3.4, 20, 7.4, t, fc="white", ec="#cfc6f5", hs=8.8)
    for y in (66.2, 50, 35, 20):
        arrow((76, y), (86, y), "#6a4ce2", ls=(0, (4, 2)))
    ax.text(96, 70.9 - 13.4, "Never on the ledger:\ntelemetry, weights,\nindicators, incident detail", ha="center", va="center", fontsize=8.2, color="#b3261e")
    box(3, 3, 45, 8, "CTI exchange next to the model", "Signed STIX 2.1; two sightings before a block", fc="#ffffff", hs=9.8)
    box(51, 3, 57, 8, "Federation council", "Five members and an independent auditor: rules, disputes, exit", fc="#ffffff", hs=9.8)
    save(fig, "fig1_architecture" + ("" if org == "Bank" else "_healthcare"))


def draw():
    R = json.loads((OUT / "results.json").read_text())
    for f in (value, rules, attacks, privacy, sybil):
        f(R)
    architecture("finance"); architecture("healthcare")
