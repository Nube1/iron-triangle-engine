"""Every number quoted in the manuscript, written to results/paper_numbers.json."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from itf.payments import (annuity_factor_priced, cure_risk_pool, cure_risk_rate,
                          exit_access, expected_S, paired_se, queue,
                          rebate_price_priced)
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
base_st = Setting()
Ae_m = annuity_factor_priced(base_st, .08, 15)
Ae_p = annuity_factor_priced(base_st, .095, 15)
J["pricing"] = dict(A_nominal=A_m, A_expected=Ae_m, c_nominal=3.5e6 / A_m,
                    c_expected=3.5e6 / Ae_m,
                    nominal_participation_error=(3.5e6 / A_m) * Ae_m / 3.5e6 - 1,
                    rebate_price=rebate_price_priced(base_st, .08, 15),
                    success_cap_expected=3.5e6 * a_p / Ae_m,
                    warranty_saving_expected=1 - Ae_p / Ae_m)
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
    lump = simulate(st, schemes[0], N, SEED)
    for sc in schemes:
        res = simulate(st, sc, N, SEED)
        s = res.summary(CEIL)
        s["dENPC_vs_lump"] = float(res.pv.mean() - lump.pv.mean())
        s["dENPC_se"] = paired_se(res, lump)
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
    for sc in schemes + [Scheme("Rebate, repriced for exit", "rebate", price_exit=True)]:
        s_ = simulate(st, sc, N, SEED).summary(CEIL)
        r[sc.name] = dict(ENPC=s_["ENPC_mean"], CVaR95=s_["CVaR95"])
    r["P_repriced"] = rebate_price_priced(st, .08, 15, h)
    J["exit"].append(r)

# ---------------------------------------------------------- CCO funding-rate sensitivity
J["cco_rate"] = []
for rf in (r_cco, 0.065, 0.070, 0.080, 0.095):
    row = {"rate": rf}
    for tag, enrol in [("staggered", (5,) * 10), ("together", (50,))]:
        st = Setting(enrol=enrol, budget=CEIL)
        for kind, nm in (("warranty", "annuity"), ("installment", "instalments")):
            s_ = simulate(st, Scheme(nm, kind, r_fund=rf), N, SEED).summary(CEIL)
            row[f"{nm}_{tag}"] = dict(ENPC=s_["ENPC_mean"], CVaR95=s_["CVaR95"],
                                      peak=s_["max_annual_p95"], breach=s_["P(breach ceiling)"])
    J["cco_rate"].append(row)

# ---------------------------------------------------------- durability sensitivity
J["durability"] = []
variants = [("Base case", {}),
            ("Scale lambda -20%", dict(lam0=12.4 * 0.8, lam_sd=1.5 * 0.8)),
            ("Scale lambda +20%", dict(lam0=12.4 * 1.2, lam_sd=1.5 * 1.2)),
            ("Shape k - 0.3", dict(k0=1.5)),
            ("Shape k + 0.3", dict(k0=2.1)),
            ("Durability independent across patients", dict(shared_durability=False))]
for label, kw in variants:
    row = {"variant": label}
    for tag, enrol in [("staggered", (5,) * 10), ("together", (50,))]:
        st = Setting(enrol=enrol, budget=CEIL, **kw)
        for sc in schemes:
            s_ = simulate(st, sc, N, SEED).summary(CEIL)
            row.setdefault(sc.name, {})[tag] = dict(ENPC=s_["ENPC_mean"], CVaR95=s_["CVaR95"],
                                                   peak=s_["max_annual_p95"],
                                                   breach=s_["P(breach ceiling)"])
    J["durability"].append(row)

# ---------------------------------------------------------- budget-constrained queue
J["queue"] = {}
for sc in schemes:
    J["queue"][sc.name] = queue(Setting(), sc, ceiling=CEIL)
for C in (20e6, 30e6):
    J["queue"][f"ceiling_{int(C/1e6)}"] = {sc.name: queue(Setting(), sc, ceiling=C) for sc in schemes}

# ---------------------------------------------------------- cure risk in an SPV of annuity receivables
J["cure_pool"] = {}
for label, kw in (("shared", {}), ("independent", dict(shared_durability=False))):
    G, ratio = cure_risk_pool(Setting(**kw), r_cco, N=N)
    tr = {f"{A:.2f}-{D:.2f}": float(np.mean(np.clip(G - A, 0, None) - np.clip(G - D, 0, None)))
          for A, D in [(0, .05), (.05, .15), (.15, 1)]}
    J["cure_pool"][label] = dict(mean_ratio=float(ratio.mean()), p5_ratio=float(np.quantile(ratio, .05)),
                                 P_first_loss_exhausted=float((G >= .05).mean()),
                                 P_mezz_hit=float((G > .05).mean()), P_senior_hit=float((G > .15).mean()),
                                 tranche_EL=tr, E_G=float(G.mean()))

# ---------------------------------------------------------- exit also ends supply (access)
J["exit_access"] = {}
for h in (0.05, 0.10, 0.20):
    J["exit_access"][str(h)] = {nm: exit_access(q["per_year"], h)
                                for nm, q in J["queue"].items() if not nm.startswith("ceiling")}
    J["exit_access"][str(h)]["Fixed: 5 a year"] = exit_access([5] * 10, h)
    J["exit_access"][str(h)]["Fixed: 50 in year 0"] = exit_access([50], h)

# ---------------------------------------------------------- cure-risk premium for scheme 5
J["cure_rate"] = []
for sh in (0.25, 0.5):
    r5, sd = cure_risk_rate(Setting(), r_cco, sh, N=N)
    row = dict(sharpe=sh, sd_ratio=sd, rate=r5)
    for tag, enrol in [("staggered", (5,) * 10), ("together", (50,))]:
        s_ = simulate(Setting(enrol=enrol, budget=CEIL), Scheme("a5", "warranty", r_fund=r5), N, SEED).summary(CEIL)
        row[tag] = dict(ENPC=s_["ENPC_mean"], CVaR95=s_["CVaR95"], peak=s_["max_annual_p95"],
                        breach=s_["P(breach ceiling)"])
    J["cure_rate"].append(row)
for tag, enrol in [("staggered", (5,) * 10)]:
    pass

# ---------------------------------------------------------- manufacturer discount rate
J["rm"] = []
for rm in (0.06, 0.08, 0.10):
    row = {"r_m": rm}
    st = Setting(enrol=(5,) * 10, budget=CEIL, r_m=rm)
    for sc in schemes[:4]:
        s_ = simulate(st, sc, N, SEED).summary(CEIL)
        row[sc.name] = dict(ENPC=s_["ENPC_mean"], CVaR95=s_["CVaR95"], breach=s_["P(breach ceiling)"])
    J["rm"].append(row)

# ---------------------------------------------------------- tranche RPV01 for spread reconciliation
for A, D in [(0, .05), (.05, .15), (.15, 1), (0, 1)]:
    J["cco"]["tranches"][f"{A:.2f}-{D:.2f}"]["rpv01"] = pr.legs(A, D)[1]

# ---------------------------------------------------------- administration and SPV fixed costs
J["costs"] = []
for adm in (0, 25e3, 50e3, 100e3):
    for fix in (0, 1e6, 3e6, 5e6):
        row = dict(admin=adm, fixed=fix)
        for tag, enrol in [("staggered", (5,) * 10), ("together", (50,))]:
            st = Setting(enrol=enrol, budget=CEIL, admin_cost=adm)
            for nm, sc in (("inst8", Scheme("i8", "installment")),
                           ("instCCO", Scheme("ic", "installment", r_fund=r_cco, fixed_cost=fix)),
                           ("lump", Scheme("l", "lump"))):
                if nm != "instCCO" and fix > 0:
                    continue
                s_ = simulate(st, sc, N, SEED).summary(CEIL)
                row[f"{nm}_{tag}"] = dict(ENPC=s_["ENPC_mean"], peak=s_["max_annual_p95"],
                                          breach=s_["P(breach ceiling)"])
        J["costs"].append(row)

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
print(json.dumps({k: J[k] for k in ("pricing", "closed")}, indent=1, default=float))
for tag in ("staggered", "together"):
    print(tag)
    for r in J["main"][tag]:
        print(f"  {r['scheme']:42s} {r['ENPC_mean']/1e6:6.3f} ({r['ENPC_p2.5']/1e6:.2f}-{r['ENPC_p97.5']/1e6:.2f}) "
              f"{r['CVaR95']/1e6:6.3f} tot {r['max_annual_p95']/1e6:7.2f} {r['P(breach ceiling)']:.3f} "
              f"ther {r['therapy_peak_p95']/1e6:7.2f} {r['P(therapy breach)']:.3f} "
              f"d={r['dENPC_vs_lump']/1e6:+.3f} se={r['dENPC_se']:.0f}")
print("exit")
for e in J["exit"]:
    print(" ", e["h"], {k: round(v["ENPC"] / 1e6, 3) for k, v in e.items() if isinstance(v, dict)})
print("cco_rate")
for r in J["cco_rate"]:
    print(" ", round(r["rate"], 4), {k: (round(v["ENPC"] / 1e6, 3), round(v["peak"] / 1e6, 1), round(v["breach"], 3)) for k, v in r.items() if k != "rate"})
print("queue")
for k, v in J["queue"].items():
    if not k.startswith("ceiling"):
        print(f"  {k:42s}", v["per_year"][:12], "all by", v["year_all_treated"], "mean wait", round(v["mean_wait_years"], 2), "by10", v["by_year10"])
for C in ("ceiling_20", "ceiling_30"):
    print(" ", C, {k: (v["year_all_treated"], round(v["mean_wait_years"], 2)) for k, v in J["queue"][C].items()})
print("cure_pool", json.dumps(J["cure_pool"], indent=1))
print("exit repriced", [(e["h"], round(e["P_repriced"] / 1e6, 3), round(e["Rebate, repriced for exit"]["ENPC"] / 1e6, 3), round(e["Rebate, repriced for exit"]["CVaR95"] / 1e6, 3), round(e["Lump sum with outcome rebate"]["ENPC"] / 1e6, 3)) for e in J["exit"]])
print("costs")
for r in J["costs"]:
    print(" ", r["admin"], r["fixed"], {k: (round(v["ENPC"] / 1e6, 3), round(v["peak"] / 1e6, 2), round(v["breach"], 3)) for k, v in r.items() if isinstance(v, dict)})
print("exit_access", json.dumps({h: {k[:28]: (round(v["expected_treated"], 1), round(v["expected_by_year10"], 1), round(v["P_all_treated"], 3)) for k, v in d.items()} for h, d in J["exit_access"].items()}, indent=1))
print("cure_rate", json.dumps(J["cure_rate"], indent=1, default=float))
print("rm", json.dumps([{k: (v if not isinstance(v, dict) else (round(v["ENPC"] / 1e6, 3), round(v["CVaR95"] / 1e6, 3), round(v["breach"], 3))) for k, v in r.items()} for r in J["rm"]], indent=1))
print("durability")
for r in J["durability"]:
    print(" ", r["variant"])
    for k, v in r.items():
        if k != "variant":
            print("    ", f"{k:40s}", {t: (round(x["ENPC"] / 1e6, 3), round(x["CVaR95"] / 1e6, 3), round(x["peak"] / 1e6, 1), round(x["breach"], 3)) for t, x in v.items()})
