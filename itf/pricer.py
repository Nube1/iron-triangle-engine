"""Multi-period tranche pricing on the exact loss law.

Failure times are driven by the same latent X_i at every date (static
one-factor copula): name i has failed by t iff X_i <= F^{-1}(p_i(t)) with
p_i(t) = 1 - exp(-h_i t).  Expected tranche loss is therefore computed date
by date from exact loss laws.

Conventions (all per unit of tranche notional W = D - A):
  protection leg  PL   = sum_k B(t_k) [EL(t_k) - EL(t_{k-1})]
  risky PV01      RPV01 = sum_k d_k B(t_k) [W - (EL(t_k) + EL(t_{k-1}))/2] / W
  fair spread     s*   = PL / (W * RPV01)
  upfront at a fixed running spread s0:  U = PL/W - s0 * RPV01
  funded note: pay W, receive coupon c on the outstanding notional and the
  written-down principal at T; fair c = (1 - B(T)(1 - EL(T)/W)) / RPV01.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .copula import OneFactor
from .loss_law import poisson_binomial, tranche_payoff


def hazard_from_pd(pd_horizon, horizon: float):
    """Flat hazard reproducing a cumulative failure probability at `horizon`."""
    return -np.log1p(-np.asarray(pd_horizon, float)) / horizon


def count_pmf_by_time(model: OneFactor, hazards, times, m_z=64, m_w=24):
    """Exact failure-count pmf at each date, shape (len(times), n+1)."""
    h = np.asarray(hazards, float)
    t = np.asarray(times, float)
    p = 1 - np.exp(-np.outer(t, h))                      # (n_t, n)
    z, w, wt = model.nodes(m_z, m_w)
    q = model.cond_pd(p[None, None], z[:, None, None, None], w[None, :, None, None])
    pmf = poisson_binomial(q)                            # (m_z, m_w, n_t, n+1)
    out = np.tensordot(wt, pmf, axes=([0, 1], [0, 1]))
    return out / out.sum(axis=1, keepdims=True)


@dataclass
class TranchePricer:
    times: np.ndarray        # payment dates t_1..t_K
    pmfs: np.ndarray         # (K, n+1) failure-count pmf at each date
    lgd: float
    r: float                 # flat continuously compounded risk-free rate

    @classmethod
    def build(cls, model, hazards, maturity, freq=4, lgd=1.0, r=0.03, **kw):
        times = np.arange(1, int(round(maturity * freq)) + 1) / freq
        return cls(times, count_pmf_by_time(model, hazards, times, **kw), lgd, r)

    @property
    def n(self):
        return self.pmfs.shape[1] - 1

    def _el(self, A, D):
        g = self.lgd * np.arange(self.n + 1) / self.n
        el = self.pmfs @ tranche_payoff(g, A, D)
        return np.concatenate([[0.0], el])               # EL(t_0 = 0) = 0

    def legs(self, A, D):
        W = D - A
        el = self._el(A, D)
        t = np.concatenate([[0.0], self.times])
        B = np.exp(-self.r * t)
        dt = np.diff(t)
        pl = float(np.sum(B[1:] * np.diff(el)))
        rpv01 = float(np.sum(dt * B[1:] * (W - 0.5 * (el[1:] + el[:-1])))) / W
        return pl, rpv01, el, B

    def spread(self, A, D):
        pl, rpv01, *_ = self.legs(A, D)
        return pl / ((D - A) * rpv01)

    def upfront(self, A, D, running=0.05):
        pl, rpv01, *_ = self.legs(A, D)
        return pl / (D - A) - running * rpv01

    def funded_coupon(self, A, D):
        W = D - A
        pl, rpv01, el, B = self.legs(A, D)
        return (1 - B[-1] * (1 - el[-1] / W)) / rpv01

    def expected_loss_at_maturity(self, A, D):
        return float(self._el(A, D)[-1])
