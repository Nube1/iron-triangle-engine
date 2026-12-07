"""Payer cash flows under alternative payment schemes, and the decomposition.

Conventions (one patient treated in calendar year e):
  lump          V0 at e
  installment   V0 / a(r_fund) at e+1..e+n_c, unconditional
  warranty      c* = V0 / A(r_fund) at e+t while the therapy works (T >= t)
where a(r) = sum_t (1+r)^-t and A(r) = sum_t S(t)(1+r)^-t, both priced on the
contract's nominal durability (k0, lam0).  r_fund is the rate at which the
seller of the instalments (manufacturer, or an SPV) discounts them.
Factor replacement F per year is paid in every year t <= H with T < t, under
every scheme: payment design does not change biology.

Optional cold chain: one shipment per patient.  If `payer_bears_cold_chain`,
a destroyed dose costs the payer a replacement V0 at e.  With the PCD the
payer pays premium (1+loading) E[Pi] at e and receives Pi.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from .cold_chain import ColdChain


def annuity(r, n):
    t = np.arange(1, n + 1)
    return float(((1 + r) ** -t).sum())


def weibull_S(t, k, lam):
    return np.exp(-(np.asarray(t, float) / lam) ** k)


def surv_annuity(r, n, k, lam):
    t = np.arange(1, n + 1)
    return float((weibull_S(t, k, lam) * (1 + r) ** -t).sum())


def rebate_price(V0, r, n, k, lam):
    """Up-front price P of a lump sum with a pro-rata outcome rebate, set so
    that the manufacturer's PV at r equals V0 when it never exits:
    P (1 - R) = V0, R = sum_t [S(t-1) - S(t)] (n - t + 1)/n (1+r)^-t."""
    t = np.arange(1, n + 1)
    f = weibull_S(t - 1, k, lam) - weibull_S(t, k, lam)
    R = float((f * (n - t + 1) / n * (1 + r) ** -t).sum())
    return V0 / (1 - R)


def gini(x):
    x = np.sort(np.asarray(x, float))
    n = x.size
    if x.sum() <= 0:
        return 0.0
    i = np.arange(1, n + 1)
    return float((2 * (i * x).sum()) / (n * x.sum()) - (n + 1) / n)


@dataclass
class Setting:
    V0: float = 3.5e6
    r_p: float = 0.095          # payer discount rate
    r_m: float = 0.080          # manufacturer WACC
    F: float = 120_000.0        # factor replacement per year after waning
    H: int = 20                 # clinical horizon per patient (years)
    n_c: int = 15               # contract horizon (years)
    k0: float = 1.8
    lam0: float = 12.4
    k_sd: float = 0.3
    lam_sd: float = 1.5
    enrol: tuple = (5,) * 10    # patients treated in calendar years 0, 1, ...
    budget: float = 12e6        # hard annual ceiling for this programme (USD)
    exit_hazard: float = 0.0    # annual hazard that the manufacturer leaves the market
    cold: ColdChain | None = None
    payer_bears_cold_chain: bool = True


@dataclass
class Scheme:
    name: str
    kind: str                   # 'lump' | 'installment' | 'warranty' | 'rebate'
    r_fund: float | None = None  # None -> Setting.r_m
    pcd_trigger: float | None = None  # None -> no parametric cover
    pcd_loading: float = 0.0


def simulate(st: Setting, sc: Scheme, N: int = 20_000, seed: int = 20260729):
    """Common random numbers: the same seed gives the same patients, waning
    times and cold-chain events for every scheme, so differences between
    schemes are not Monte Carlo noise."""
    rng = np.random.default_rng(seed)
    enrol = np.repeat(np.arange(len(st.enrol)), st.enrol)       # treatment year
    n_pat = enrol.size
    span = enrol.max() + st.H + 1
    k = np.clip(rng.normal(st.k0, st.k_sd, N), 0.2, None)
    lam = np.clip(rng.normal(st.lam0, st.lam_sd, N), 0.5, None)
    U = rng.random((N, n_pat))
    T = lam[:, None] * (-np.log(U)) ** (1 / k[:, None])          # waning time
    # manufacturer exit time, one per scenario (drawn always, for CRN)
    Ex = rng.exponential(1.0, N) / st.exit_hazard if st.exit_hazard > 0 else np.full(N, np.inf)

    # cold chain draws (always drawn, so CRN holds across schemes)
    if st.cold is not None:
        dose, index = st.cold.simulate(N * n_pat, rng)
        dose = dose.reshape(N, n_pat)
        index = index.reshape(N, n_pat)

    r_f = st.r_m if sc.r_fund is None else sc.r_fund
    out = np.zeros((N, span))
    pv = np.zeros(N)
    disc = (1 + st.r_p) ** -np.arange(span)
    t = np.arange(1, st.H + 1)
    for j, e in enumerate(enrol):
        snap = out[:, e:].copy()
        waned = T[:, j:j + 1] < t[None, :]                      # (N, H)
        out[:, e + 1:e + 1 + st.H] += st.F * waned
        if sc.kind == "lump":
            out[:, e] += st.V0
        elif sc.kind == "installment":
            out[:, e + 1:e + 1 + st.n_c] += st.V0 / annuity(r_f, st.n_c)
        elif sc.kind == "warranty":
            c = st.V0 / surv_annuity(r_f, st.n_c, st.k0, st.lam0)
            out[:, e + 1:e + 1 + st.n_c] += c * (~waned[:, :st.n_c])
        elif sc.kind == "rebate":
            # pay P up front (priced so the manufacturer gets V0 in PV at
            # r_fund); if the therapy fails in contract year t it refunds the
            # unexpired share P (n_c - t + 1)/n_c,
            # but only if it is still in the market at calendar time e + t.
            P = rebate_price(st.V0, r_f, st.n_c, st.k0, st.lam0)
            out[:, e] += P
            tf = np.ceil(T[:, j]).astype(int)                     # first year waned
            tf = np.maximum(tf, 1)
            hit = (tf <= st.n_c) & (Ex > e + tf)
            refund = P * (st.n_c - tf + 1) / st.n_c
            rows = np.nonzero(hit)[0]
            np.add.at(out, (rows, e + tf[rows]), -refund[rows])
        else:
            raise ValueError(sc.kind)
        if st.cold is not None and st.payer_bears_cold_chain:
            lost = dose[:, j] > st.cold.d_star
            out[:, e] += st.V0 * lost
            if sc.pcd_trigger is not None:
                pay = st.V0 * (index[:, j] > sc.pcd_trigger)
                prem = (1 + sc.pcd_loading) * _fair_premium(st.cold, sc.pcd_trigger)
                out[:, e] += prem - pay
        pv += (out[:, e:] - snap) @ disc[:span - e]
    pv /= n_pat      # each patient discounted to its own treatment year
    return Result(sc.name, pv, out)


_PREM_CACHE: dict = {}


def _fair_premium(cold: ColdChain, trigger: float) -> float:
    key = (cold, trigger)
    if key not in _PREM_CACHE:
        _PREM_CACHE[key] = cold.evaluate(trigger, n=2_000_000, seed=99)["E_payout"]
    return _PREM_CACHE[key]


@dataclass
class Result:
    name: str
    pv: np.ndarray            # ENPC per patient, per iteration
    outlay: np.ndarray        # (N, years) cohort outlay

    def summary(self, budget: float, alpha: float = 0.95, batches: int = 20):
        pv = self.pv
        var = np.quantile(pv, alpha)
        cvar = pv[pv >= var].mean()
        # Monte Carlo standard errors by batch means
        b = np.array_split(np.arange(pv.size), batches)
        se = lambda f: float(np.std([f(pv[i]) for i in b], ddof=1) / np.sqrt(batches))
        cv = lambda x: x[x >= np.quantile(x, alpha)].mean()
        live = self.outlay[:, self.outlay.any(axis=0)]
        mx = live.max(axis=1)
        return {
            "scheme": self.name,
            "ENPC_mean": float(pv.mean()), "ENPC_se": se(np.mean),
            "ENPC_p2.5": float(np.quantile(pv, 0.025)),
            "ENPC_p97.5": float(np.quantile(pv, 0.975)),
            "VaR95": float(var), "CVaR95": float(cvar), "CVaR95_se": se(cv),
            "Gini_outlay": float(np.mean([gini(r) for r in live[:2000]])),
            "max_annual_mean": float(mx.mean()),
            "max_annual_p95": float(np.quantile(mx, 0.95)),
            "P(breach ceiling)": float((mx > budget).mean()),
        }


def decomposition(st: Setting, steps: list[Scheme], N=20_000, seed=20260729):
    """Sequential decomposition: each step's change in every metric relative
    to the previous step, under common random numbers."""
    rows = [simulate(st, s, N, seed).summary(st.budget) for s in steps]
    for prev, cur in zip(rows[:-1], rows[1:]):
        cur["dENPC_vs_prev"] = cur["ENPC_mean"] - prev["ENPC_mean"]
        cur["dCVaR_vs_prev"] = cur["CVaR95"] - prev["CVaR95"]
    return rows
