"""Manuscript figures from results/paper_numbers.json (run paper_numbers.py first)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
J = json.loads((ROOT / "results" / "paper_numbers.json").read_text())
FIG = ROOT / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
    "axes.spines.right": False, "xtick.direction": "out", "ytick.direction": "out",
    "legend.frameon": False, "axes.titlelocation": "left", "savefig.dpi": 400,
    "savefig.bbox": "tight", "pdf.fonttype": 42, "font.family": "DejaVu Sans"})

CEIL = 25.0
# colour per scheme, reused in every panel (Okabe-Ito, colour-blind safe)
COL = {"Lump sum": "#000000",
       "Instalments (manufacturer funds, 8%)": "#0072B2",
       "Outcome-based annuity (8%)": "#D55E00",
       "Lump sum with outcome rebate": "#999999",
       "Outcome-based annuity, CCO-funded": "#E69F00",
       "Instalments, CCO-funded": "#009E73"}
SHORT = {"Lump sum": "Lump sum",
         "Instalments (manufacturer funds, 8%)": "Instalments, 8%",
         "Outcome-based annuity (8%)": "Outcome annuity, 8%",
         "Lump sum with outcome rebate": "Lump sum + rebate",
         "Outcome-based annuity, CCO-funded": "Outcome annuity, CCO",
         "Instalments, CCO-funded": "Instalments, CCO"}

# ------------------------------------------------------------------ Figure 1
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1.35, 1]})
prof = J["profiles"]["staggered"]
show = ["Lump sum", "Instalments (manufacturer funds, 8%)",
        "Outcome-based annuity (8%)", "Instalments, CCO-funded"]
years = np.arange(len(prof["Lump sum"]["median"]))
last = {}
for name in show:
    med = np.array(prof[name]["median"]) / 1e6
    hi = np.array(prof[name]["p95"]) / 1e6
    a.plot(years, med, color=COL[name], lw=1.6)
    if name == "Outcome-based annuity (8%)":
        a.fill_between(years, med, hi, color=COL[name], alpha=0.15, lw=0)
    last[name] = med
a.axhline(CEIL, color="0.4", lw=0.8, ls="--")
a.text(29, CEIL - 0.6, "ceiling, US$25M", ha="right", va="top", fontsize=8, color="0.3")
a.legend([plt.Line2D([], [], color=COL[n], lw=1.6) for n in show],
         [SHORT[n] for n in show], loc="upper left", ncol=2, columnspacing=0.8,
         handlelength=1.4, borderaxespad=0.1)
a.set_xlabel("Year of programme")
a.set_ylabel("Cohort outlay (US$ million)")
a.set_title("Five patients a year: instalments stack up")
a.set_xlim(-0.5, 30)
a.set_ylim(0, 33)

# panel b: peak annual outlay (95th percentile) by scheme and enrolment
names = [r["scheme"] for r in J["main"]["staggered"]]
y = np.arange(len(names))[::-1]
for tag, mk, off in (("staggered", "o", 0.12), ("together", "s", -0.12)):
    vals = [r["max_annual_p95"] / 1e6 for r in J["main"][tag]]
    for yi, v, nm in zip(y, vals, names):
        b.plot(v, yi + off, mk, color=COL[nm], ms=5,
               mfc=COL[nm] if tag == "staggered" else "white", mew=1.2)
b.axvline(CEIL, color="0.4", lw=0.8, ls="--")
b.set_xscale("log")
b.set_xticks([10, 20, 50, 100, 200])
b.set_xticklabels(["10", "20", "50", "100", "200"])
b.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
b.set_xlim(12, 280)
b.set_yticks(y)
b.set_yticklabels([SHORT[n] for n in names])
b.set_ylim(-0.6, len(names) - 0.4)
b.set_xlabel("Peak annual outlay, 95th pct (US$ million)")
b.set_title("Peak outlay by scheme")
b.plot([], [], "o", color="0.2", ms=5, label="5 patients a year")
b.plot([], [], "s", color="0.2", mfc="white", mew=1.2, ms=5, label="all 50 in year 0")
b.legend(loc="lower right", handletextpad=0.3, borderaxespad=0.2)
for ax, L in ((a, "a"), (b, "b")):
    ax.text(-0.14 if L == "a" else -0.62, 1.04, L, transform=ax.transAxes,
            fontsize=10, fontweight="bold", va="bottom")
fig.tight_layout(w_pad=1.2)
fig.savefig(FIG / "Figure1.png")
fig.savefig(FIG / "Figure1.pdf")

# ------------------------------------------------------------------ Figure 2
fig, ax = plt.subplots(figsize=(3.5, 2.6))
n = np.array([r["n"] for r in J["pool"]])
ret = np.array([r["retained"] for r in J["pool"]])
exh = np.array([r["exhausted"] for r in J["pool"]])
ax.plot(n, ret, "o-", color="#0072B2", ms=4, lw=1.4)
ax.plot(n, exh, "s-", color="#D55E00", ms=4, lw=1.4)
ax.axvline(20, color="0.5", lw=0.8, ls=":")
ax.text(21.5, 0.33, "n = 1/A = 20", fontsize=8, color="0.3")
ax.text(40, 0.40, "share of expected loss\npassed through", color="#0072B2",
        fontsize=8, va="center")
ax.text(40, 0.79, "P(first-loss tranche\nexhausted)", color="#D55E00",
        fontsize=8, va="center")
ax.set_xscale("log")
ax.set_xticks([5, 10, 20, 50, 100, 200])
ax.set_xticklabels(["5", "10", "20", "50", "100", "200"])
ax.set_ylim(0.25, 0.85)
ax.set_xlim(4, 230)
ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_xlabel("Therapies in the pool, n")
ax.set_ylabel("Probability or share")
ax.set_title("A 5% first loss stays thin at any pool size")
fig.savefig(FIG / "Figure2.png")
fig.savefig(FIG / "Figure2.pdf")
print("written", sorted(p.name for p in FIG.iterdir()))
