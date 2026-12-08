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


def expected_S(t, k0, lam0, k_sd, lam_sd, m=40):
    """E[S(t)] over the seller's durability distribution (k, lam normal,
    clipped as in the simulation), by Gauss-Hermite quadrature."""
    t = np.asarray(t, float)
    if k_sd == 0 and lam_sd == 0:
        return weibull_S(t, k0, lam0)
    x, w = np.polynomial.hermite_e.hermegauss(m)
    w = w / w.sum()
    kk = np.clip(k0 + k_sd * x, 0.2, None)
    ll = np.clip(lam0 + lam_sd * x, 0.5, None)
    S = np.exp(-(t[None, None, :] / ll[None, :, None]) ** kk[:, None, None])
    return np.tensordot(np.outer(w, w), S, axes=([0, 1], [0, 1]))


def priced_S(st, n):
    """Survival curve the seller prices on (expected or nominal)."""
    t = np.arange(0, n + 1)
    if st.pricing == "expected":
        return expected_S(t, st.k0, st.lam0, st.k_sd, st.lam_sd)
    return weibull_S(t, st.k0, st.lam0)


def annuity_factor_priced(st, r, n):
    S = priced_S(st, n)
    t = np.arange(1, n + 1)
    return float((S[1:] * (1 + r) ** -t).sum())


def rebate_price_priced(st, r, n, h=0.0):
    """P(1 - R(h)) = V0, where R(h) is the expected PV of refunds that are paid
    only if the manufacturer is still in the market (survival exp(-h t))."""
    S = priced_S(st, n)
    t = np.arange(1, n + 1)
    f = S[:-1] - S[1:]
    R = float((f * (n - t + 1) / n * np.exp(-h * t) * (1 + r) ** -t).sum())
    return st.V0 / (1 - R)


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
    pricing: str = "expected"   # seller prices on E[S(t)] ("expected") or S(t; k0, lam0)
    shared_durability: bool = True   # one (k, lam) per scenario, or one per patient
    pretreatment_factor: bool = True  # patients awaiting treatment stay on factor
    admin_cost: float = 0.0     # administration/screening cost per patient at treatment
    cold: ColdChain | None = None
    payer_bears_cold_chain: bool = True


@dataclass
class Scheme:
    name: str
    kind: str                   # 'lump' | 'installment' | 'warranty' | 'rebate'
    r_fund: float | None = None  # None -> Setting.r_m
    pcd_trigger: float | None = None  # None -> no parametric cover
    pcd_loading: float = 0.0
    fixed_cost: float = 0.0     # one-off programme cost at year 0 (e.g. SPV set-up)
    price_exit: bool = False    # rebate priced with exit-contingent refunds


def simulate(st: Setting, sc: Scheme, N: int = 20_000, seed: int = 20260729):
    """Common random numbers: the same seed gives the same patients, waning
    times and cold-chain events for every scheme, so differences between
    schemes are not Monte Carlo noise."""
    rng = np.random.default_rng(seed)
    enrol = np.repeat(np.arange(len(st.enrol)), st.enrol)       # treatment year
    n_pat = enrol.size
    span = enrol.max() + st.H + 1
    shape = (N, 1) if st.shared_durability else (N, n_pat)
    k = np.clip(rng.normal(st.k0, st.k_sd, shape), 0.2, None)
    lam = np.clip(rng.normal(st.lam0, st.lam_sd, shape), 0.5, None)
    U = rng.random((N, n_pat))
    T = lam * (-np.log(U)) ** (1 / k)                            # waning time
    # manufacturer exit time, one per scenario (drawn always, for CRN)
    Ex = rng.exponential(1.0, N) / st.exit_hazard if st.exit_hazard > 0 else np.full(N, np.inf)

    # cold chain draws (always drawn, so CRN holds across schemes)
    if st.cold is not None:
        dose, index = st.cold.simulate(N * n_pat, rng)
        dose = dose.reshape(N, n_pat)
        index = index.reshape(N, n_pat)

    r_f = st.r_m if sc.r_fund is None else sc.r_fund
    out = np.zeros((N, span))          # therapy payments, premiums, refunds
    fac = np.zeros((N, span))          # factor replacement, all programme patients
    pv = np.zeros(N)
    disc = (1 + st.r_p) ** -np.arange(span)
    t = np.arange(1, st.H + 1)
    out[:, 0] += sc.fixed_cost
    for j, e in enumerate(enrol):
        snap = out[:, e:].copy()
        out[:, e] += st.admin_cost
        waned = T[:, j:j + 1] < t[None, :]                      # (N, H)
        post = st.F * waned
        fac[:, e + 1:e + 1 + st.H] += post
        if st.pretreatment_factor and e > 0:
            fac[:, :e] += st.F                                  # on factor while waiting
        if sc.kind == "lump":
            out[:, e] += st.V0
        elif sc.kind == "installment":
            out[:, e + 1:e + 1 + st.n_c] += st.V0 / annuity(r_f, st.n_c)
        elif sc.kind == "warranty":
            c = st.V0 / annuity_factor_priced(st, r_f, st.n_c)
            out[:, e + 1:e + 1 + st.n_c] += c * (~waned[:, :st.n_c])
        elif sc.kind == "rebate":
            # pay P up front (priced so the manufacturer gets V0 in PV at
            # r_fund); if the therapy fails in contract year t it refunds the
            # unexpired share P (n_c - t + 1)/n_c,
            # but only if it is still in the market at calendar time e + t.
            P = rebate_price_priced(st, r_f, st.n_c, st.exit_hazard if sc.price_exit else 0.0)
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
        pv += (out[:, e:] - snap) @ disc[:span - e] + post @ disc[1:st.H + 1]
    pv /= n_pat      # each patient discounted to its own treatment year
    pv += sc.fixed_cost / n_pat
    return Result(sc.name, pv, out + fac, out)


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
    outlay: np.ndarray        # (N, years) total programme outlay (therapy + factor)
    therapy: np.ndarray = None  # (N, years) therapy outlay only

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
        mxt = self.therapy.max(axis=1) if self.therapy is not None else mx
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
            "therapy_peak_p95": float(np.quantile(mxt, 0.95)),
            "P(therapy breach)": float((mxt > budget).mean()),
        }


def decomposition(st: Setting, steps: list[Scheme], N=20_000, seed=20260729):
    """Sequential decomposition: each step's change in every metric relative
    to the previous step, under common random numbers."""
    rows = [simulate(st, s, N, seed).summary(st.budget) for s in steps]
    for prev, cur in zip(rows[:-1], rows[1:]):
        cur["dENPC_vs_prev"] = cur["ENPC_mean"] - prev["ENPC_mean"]
        cur["dCVaR_vs_prev"] = cur["CVaR95"] - prev["CVaR95"]
    return rows


def paired_se(a: "Result", b: "Result", batches: int = 20) -> float:
    """Batch-means standard error of mean(a.pv - b.pv) under common random numbers."""
    d = a.pv - b.pv
    m = [d[i].mean() for i in np.array_split(np.arange(d.size), batches)]
    return float(np.std(m, ddof=1) / np.sqrt(batches))


def commitment_profile(st: Setting, sc: Scheme):
    """Conservative (worst-case) yearly outlay of one treated patient, years
    0..H after treatment: the therapy payment due plus factor replacement as if
    expression were already lost. Used by the budget-constrained queue."""
    r_f = st.r_m if sc.r_fund is None else sc.r_fund
    prof = np.full(st.H + 1, st.F, float)
    prof[0] = st.admin_cost
    if sc.kind == "lump":
        prof[0] += st.V0
    elif sc.kind == "rebate":
        prof[0] += rebate_price_priced(st, r_f, st.n_c, st.exit_hazard if sc.price_exit else 0.0)
    elif sc.kind == "installment":
        prof[1:st.n_c + 1] += st.V0 / annuity(r_f, st.n_c)
    elif sc.kind == "warranty":
        c = st.V0 / annuity_factor_priced(st, r_f, st.n_c)
        prof[1:st.n_c + 1] = np.maximum(c, st.F)      # pay c* or factor, not both
    return prof


def queue(st: Setting, sc: Scheme, n_patients: int = 50, ceiling: float = 25e6,
          years: int = 60):
    """Treat waiting patients each year only while the worst-case committed
    outlay of every future year stays under the ceiling. Patients not yet
    treated cost F a year. Returns the number treated in each year."""
    prof = commitment_profile(st, sc)
    span = years + st.H + 2
    committed = np.zeros(span)
    committed[0] += sc.fixed_cost
    waiting, treated = n_patients, []
    for y in range(years):
        k_best = 0
        for k in range(waiting, 0, -1):
            trial = committed.copy()
            trial[y:y + st.H + 1] += k * prof
            trial[y:] += (waiting - k) * st.F
            if np.all(trial[y:] <= ceiling + 1e-6):
                k_best = k
                break
        committed[y:y + st.H + 1] += k_best * prof
        committed[y] += (waiting - k_best) * st.F
        waiting -= k_best
        treated.append(k_best)
        if waiting == 0:
            break
    treated = np.array(treated + [0] * (years - len(treated)))
    cum = np.cumsum(treated)
    done = int(np.argmax(cum >= n_patients)) if cum[-1] >= n_patients else None
    wait = float((np.arange(years) * treated).sum() / max(cum[-1], 1))
    return dict(per_year=treated.tolist(), year_all_treated=done,
                by_year5=int(cum[min(5, years - 1)]), by_year10=int(cum[min(10, years - 1)]),
                mean_wait_years=wait, untreated=int(n_patients - cum[-1]))


def cure_risk_pool(st: Setting, r_fund: float, N: int = 20_000, n: int = 50,
                   seed: int = 20260729):
    """Pool of outcome-contingent annuity receivables held by an SPV: realised
    PV (at r_fund) of n patients' annuity payments relative to the price paid
    (V0 per patient). Returns the pool loss fraction G = (1 - PV/V0)^+ per
    scenario, with durability shared or independent as in `st`."""
    rng = np.random.default_rng(seed)
    shape = (N, 1) if st.shared_durability else (N, n)
    k = np.clip(rng.normal(st.k0, st.k_sd, shape), 0.2, None)
    lam = np.clip(rng.normal(st.lam0, st.lam_sd, shape), 0.5, None)
    T = lam * (-np.log(rng.random((N, n)))) ** (1 / k)
    c = st.V0 / annuity_factor_priced(st, r_fund, st.n_c)
    t = np.arange(1, st.n_c + 1)
    disc = (1 + r_fund) ** -t
    pv = c * ((T[:, :, None] >= t[None, None, :]) * disc).sum(-1).mean(1)
    ratio = pv / st.V0
    return np.clip(1 - ratio, 0, None), ratio


def exit_access(per_year, h: float, n_patients: int = 50):
    """Access when exit also ends supply: patients scheduled in programme year y
    (y = 0, 1, ...) are treated only if the manufacturer has not exited by the
    start of that year. Exit time ~ Exp(h). Returns expected number treated,
    expected number treated by year 10 (years 0-9) and P(all treated)."""
    n = np.asarray(per_year, float)
    y = np.arange(n.size)
    surv = np.exp(-h * y)
    last = int(np.max(np.nonzero(n)[0])) if n.sum() else 0
    return dict(expected_treated=float((n * surv).sum()),
                expected_by_year10=float((n[:10] * surv[:10]).sum()),
                P_all_treated=float(np.exp(-h * last)),
                expected_untreated=float(n_patients - (n * surv).sum()))


def cure_risk_rate(st: Setting, r_base: float, sharpe: float, N: int = 20_000,
                   seed: int = 20260729):
    """All-in rate for scheme 5 once investors charge for common cure risk.
    Investors value the pool at its expected PV less a haircut of `sharpe`
    standard deviations of the PV ratio (a certainty-equivalent rule). The
    rate r5 solves A(r5) = A(r_base) (1 - sharpe * sd), so the payer's c*
    rises enough to restore the investors' value."""
    from scipy.optimize import brentq
    _, ratio = cure_risk_pool(st, r_base, N=N, seed=seed)
    sd = float(ratio.std())
    target = annuity_factor_priced(st, r_base, st.n_c) * (1 - sharpe * sd)
    r5 = brentq(lambda r: annuity_factor_priced(st, r, st.n_c) - target, r_base, 0.5)
    return r5, sd
