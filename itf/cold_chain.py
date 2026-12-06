"""Parametric cold-chain derivative (PCD) with explicit basis risk.

Per shipment: an excursion occurs with probability q_exc; its thermal dose
(degree-hours beyond the storage limit) is GPD(xi, sigma).  The dose is
destroyed when the TRUE dose exceeds d_star; loss L = V0 * 1{dose > d_star}.
The contract pays Pi = V0 * 1{index > trigger}, where the sensor index is the
true dose with multiplicative log-normal error, scaled so that
corr(log index, log dose) = log_corr on excursions.

The manuscript does not state d_star; hedge effectiveness depends on it
strongly, so it is an explicit argument here.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class ColdChain:
    V0: float = 3.5e6
    q_exc: float = 0.045
    xi: float = 0.31
    sigma: float = 4.2
    d_star: float = 10.0       # degree-hours at which the dose is destroyed
    log_corr: float = 0.85

    def simulate(self, n: int, rng):
        exc = rng.random(n) < self.q_exc
        dose = np.where(exc, stats.genpareto.rvs(self.xi, scale=self.sigma,
                                                 size=n, random_state=rng), 0.0)
        logd = np.log(dose[exc])
        sd = logd.std()
        s = 0.0 if self.log_corr >= 1 else sd * np.sqrt(1 / self.log_corr**2 - 1)
        index = np.zeros(n)
        index[exc] = dose[exc] * np.exp(s * rng.standard_normal(exc.sum()))
        return dose, index

    def evaluate(self, trigger: float, n: int = 400_000, seed: int = 1):
        rng = np.random.default_rng(seed)
        dose, index = self.simulate(n, rng)
        L = self.V0 * (dose > self.d_star)
        Pi = self.V0 * (index > trigger)
        return hedge_stats(L, Pi)

    def best_trigger(self, grid=None, **kw):
        grid = np.linspace(0.5 * self.d_star, 2.0 * self.d_star, 61) if grid is None else grid
        res = [(t, self.evaluate(t, **kw)) for t in grid]
        return max(res, key=lambda x: x[1]["HE"])


def hedge_stats(L, Pi):
    L, Pi = np.asarray(L, float), np.asarray(Pi, float)
    vL = L.var()
    he = 1 - (L - Pi).var() / vL
    rho = np.corrcoef(L, Pi)[0, 1] if Pi.var() > 0 else 0.0
    return {"HE": float(he), "rho2": float(rho**2),
            "E_loss": float(L.mean()), "E_payout": float(Pi.mean()),
            "mean_abs_basis": float(np.abs(L - Pi).mean()),
            "P(miss|loss)": float(((Pi == 0) & (L > 0)).sum() / max((L > 0).sum(), 1)),
            "P(pay|no loss)": float(((Pi > 0) & (L == 0)).sum() / max((L == 0).sum(), 1))}
