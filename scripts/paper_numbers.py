"""Every number quoted in the manuscript, written to results/paper_numbers.json."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from itf import (ColdChain, LossLaw, OneFactor, Scheme, Setting, TranchePricer,
                 annuity, calibrate_rho, gaussian_default_corr_exact,
                 hazard_from_pd, simulate, surv_annuity, tranche_bounds)

OUT = Path(__file__).resolve().parents[1] / "results"
OUT.mkdir(exist_ok=True)
J: dict = {}
N, SEED, CEIL = 20_000, 20260729, 25e6

# ---------------------------------------------------------- closed forms
A_m, A_p = surv_annuity(.08, 15, 1.8, 12.4), surv_annuity(.095, 15, 1.8, 12.4)
a_m, a_p = annuity(.08, 15), annuity(.095, 15)
J["closed"] = dict(A_m=A_m, A_p=A_p, c_star=3.5e6 / A_m,
                   warranty_saving=1 - A_p / A_m, instalment_saving=1 - a_p / a_m,
                   instalment_level=3.5e6 / a_m,
                   success_cap=3.5e6 * a_p / A_m,
                   rho_d=gaussian_default_corr_exact(.08, .12))

# ---------------------------------------------------------- CCO funding rate
pds = np.random.default_rng(1).uniform(.04, .12, 50)
r_f = 0.045
pr = TranchePricer.build(OneFactor(calibrate_rho(pds.mean(), .04)), hazard_from_pd(pds, 15),
                         15, freq=4, lgd=1.0, r=np.log1p(r_f))
tr = {f"{A:.2f}-{D:.2f}": dict(spread_bp=1e4 * pr.spread(A, D),
                               coupon=pr.funded_coupon(A, D))
      for A, D in [(0, .05), (.05, .15), (.15, 1), (0, 1)]}
pool_spread = pr.spread(0, 1)
r_cco = r_f + pool_spread + 0.0075
J["cco"] = dict(r_f=r_f, pool_spread_bp=1e4 * pool_spread, friction_bp=75,
                r_cco=r_cco, tranches=tr)

# ---------------------------------------------------------- main comparison
schemes = [Scheme("Lump sum", "lump"),
           Scheme("Instalments (manufacturer funds, 8%)", "installment"),
           Scheme("Outcome-based annuity (8%)", "warranty"),
           Scheme("Lump sum with outcome rebate", "rebate"),
           Scheme("Outcome-based annuity, CCO-funded", "warranty", r_fund=r_cco),
           Scheme("Instalments, CCO-funded", "installment", r_fund=r_cco)]
J["main"] = {}
J["profiles"] = {}
for tag, enrol in [("staggered", (5,) * 10), ("together", (50,))]:
    st = Setting(enrol=enrol, budget=CEIL)
    rows, prof = [], {}
    for sc in schemes:
        res = simulate(st, sc, N, SEED)
        s = res.summary(CEIL)
        rows.append(s)
        prof[sc.name] = dict(median=np.median(res.outlay, 0).tolist(),
                             p95=np.quantile(res.outlay, .95, 0).tolist())
    J["main"][tag] = rows
    J["profiles"][tag] = prof

# ---------------------------------------------------------- manufacturer exit
J["exit"] = []
for h in (0.0, 0.05, 0.10, 0.20):
    st = Setting(enrol=(5,) * 10, budget=CEIL, exit_hazard=h)
    r = {"h": h, "P_exit_15y": 1 - np.exp(-15 * h)}
    for sc in (Scheme("rebate", "rebate"), Scheme("annuity", "warranty")):
        s = simulate(st, sc, N, SEED).summary(CEIL)
        r[sc.name] = dict(ENPC=s["ENPC_mean"], CVaR95=s["CVaR95"])
    J["exit"].append(r)

# ---------------------------------------------------------- pool granularity
rng = np.random.default_rng(SEED)
J["pool"] = []
for n in (5, 10, 20, 50, 100, 200):
    ret, pex = [], []
    for _ in range(200):
        law = LossLaw.from_model(OneFactor(.12), rng.uniform(.04, .12, n), m_z=64)
        ret.append(law.retained_fraction(.05))
        pex.append(law.prob_exhausted(0, .05))
    J["pool"].append(dict(n=n, retained=float(np.mean(ret)), exhausted=float(np.mean(pex))))

# ---------------------------------------------------------- bounds and copulas
p, rd, n = .08, .04, 50
J["bounds"] = []
for A, D in [(0, .05), (.05, .15), (.15, 1)]:
    g = LossLaw.from_model(OneFactor(calibrate_rho(p, rd)), np.full(n, p)).tranche_el(A, D)
    t = LossLaw.from_model(OneFactor(calibrate_rho(p, rd, 10), 10), np.full(n, p)).tranche_el(A, D)
    b_pin = tranche_bounds(n, p, A, D, rho_d=rd)
    b_band = tranche_bounds(n, p, A, D, rho_d=(0, .10))
    b_free = tranche_bounds(n, p, A, D, cls="exchangeable")
    J["bounds"].append(dict(A=A, D=D, gauss=g, t10=t,
                            pin=[b_pin.lower, b_pin.upper],
                            band=[b_band.lower, b_band.upper],
                            free=[b_free.lower, b_free.upper]))
J["copula"] = []
for nu in (None, 10):
    m = OneFactor(calibrate_rho(p, rd, nu), nu)
    law = LossLaw.from_model(m, np.full(n, p))
    J["copula"].append(dict(model=m.name, rho=m.rho, tail_dep=m.tail_dependence(),
                            cvar95=law.cvar(.95), cvar99=law.cvar(.99), cvar999=law.cvar(.999)))
J["t_floor"] = {nu: OneFactor(0, nu).default_corr(.08) for nu in (3, 4, 6, 10, 30)}

# ---------------------------------------------------------- ultra-cold sensitivity
J["cold"] = []
for d in (5, 10, 20):
    cc = ColdChain(d_star=d)
    trig, s = cc.best_trigger(n=300_000)
    st = Setting(enrol=(5,) * 10, budget=CEIL, cold=cc)
    base = simulate(st, Scheme("lump", "lump"), N, SEED).summary(CEIL)
    hed = simulate(st, Scheme("pcd", "lump", pcd_trigger=trig, pcd_loading=.25), N, SEED).summary(CEIL)
    J["cold"].append(dict(d_star=d, trigger=trig, HE=s["HE"], rho2=s["rho2"],
                          miss=s["P(miss|loss)"], E_loss=s["E_loss"],
                          dENPC=hed["ENPC_mean"] - base["ENPC_mean"],
                          dCVaR=hed["CVaR95"] - base["CVaR95"]))

(OUT / "paper_numbers.json").write_text(json.dumps(J, indent=1, default=float))
print(json.dumps({k: J[k] for k in ("closed", "cco", "exit", "pool", "cold")}, indent=1, default=float))
for tag in ("staggered", "together"):
    print(tag)
    for r in J["main"][tag]:
        print(f"  {r['scheme']:42s} {r['ENPC_mean']/1e6:6.3f} {r['CVaR95']/1e6:6.3f} "
              f"{r['max_annual_p95']/1e6:7.2f} {r['P(breach ceiling)']:.3f} se={r['ENPC_se']:.0f}")
