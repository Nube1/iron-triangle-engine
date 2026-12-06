"""Exact pool-loss law by conditional independence.

Given the scenario (Z, W), failures are independent Bernoulli with
probabilities q_i(Z, W).  The number of failures K is then Poisson-binomial,
computed by the standard one-name-at-a-time recursion, and integrated over
the quadrature nodes.  No simulation noise enters any price built on it.

Pool: n equal exposures, common loss given failure `lgd`, so the pool loss
fraction is G = lgd * K / n.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .copula import OneFactor


def poisson_binomial(q: np.ndarray) -> np.ndarray:
    """pmf of the number of successes; q has shape (..., n) -> (..., n+1)."""
    q = np.asarray(q, float)
    n = q.shape[-1]
    pmf = np.zeros(q.shape[:-1] + (n + 1,))
    pmf[..., 0] = 1.0
    for j in range(n):
        qj = q[..., j:j + 1]
        pmf[..., 1:j + 2] = pmf[..., 1:j + 2] * (1 - qj) + pmf[..., 0:j + 1] * qj
        pmf[..., 0] *= (1 - q[..., j])
    return pmf


def count_pmf(model: OneFactor, pds, m_z: int = 96, m_w: int = 48) -> np.ndarray:
    """Unconditional pmf of the failure count for marginals `pds`."""
    pds = np.asarray(pds, float)
    z, w, wt = model.nodes(m_z, m_w)
    q = model.cond_pd(pds[None, None, :], z[:, None, None], w[None, :, None])
    pmf = poisson_binomial(q)                       # (m_z, m_w, n+1)
    out = np.tensordot(wt, pmf, axes=([0, 1], [0, 1]))
    return out / out.sum()


def tranche_payoff(g, A: float, D: float):
    """Loss absorbed by the [A, D] tranche, as a fraction of the pool."""
    g = np.asarray(g, float)
    return np.clip(g - A, 0.0, None) - np.clip(g - D, 0.0, None)


@dataclass
class LossLaw:
    pmf: np.ndarray          # P(K = k), k = 0..n
    lgd: float = 1.0

    @property
    def n(self) -> int:
        return self.pmf.size - 1

    @property
    def grid(self) -> np.ndarray:
        return self.lgd * np.arange(self.n + 1) / self.n

    @classmethod
    def from_model(cls, model: OneFactor, pds, lgd: float = 1.0, **kw):
        return cls(count_pmf(model, pds, **kw), lgd)

    # ---------------------------------------------------------- moments
    def mean(self) -> float:
        return float(self.pmf @ self.grid)

    def var(self) -> float:
        return float(self.pmf @ self.grid**2) - self.mean() ** 2

    def expect(self, f) -> float:
        return float(self.pmf @ f(self.grid))

    # ---------------------------------------------------------- tranches
    def tranche_el(self, A: float, D: float) -> float:
        """E[tranche loss], fraction of POOL notional."""
        return self.expect(lambda g: tranche_payoff(g, A, D))

    def tranche_etl(self, A: float, D: float) -> float:
        """E[tranche loss], fraction of TRANCHE notional."""
        return self.tranche_el(A, D) / (D - A)

    def prob_exhausted(self, A: float, D: float) -> float:
        """P(the tranche is wiped out), i.e. P(G >= D)."""
        return float(self.pmf[self.grid >= D - 1e-12].sum())

    def retained_fraction(self, A: float) -> float:
        """Share of expected pool loss NOT absorbed by a [0, A] first loss:
        E[(G - A)^+] / E[G].  This reproduces the manuscript's
        'retained LGD' row (see scripts/run_all.py)."""
        return self.expect(lambda g: np.clip(g - A, 0, None)) / self.mean()

    # ---------------------------------------------------------- tail risk
    def var_q(self, alpha: float) -> float:
        cdf = np.cumsum(self.pmf)
        return float(self.grid[np.searchsorted(cdf, alpha - 1e-12)])

    def cvar(self, alpha: float) -> float:
        """Rockafellar-Uryasev: min_z z + E[(G-z)^+]/(1-alpha).
        For a discrete law the minimum is attained at a support point."""
        best = np.inf
        for z in self.grid:
            v = z + self.expect(lambda g: np.clip(g - z, 0, None)) / (1 - alpha)
            best = min(best, v)
        return float(best)

    def default_corr(self) -> float:
        """Implied pairwise default correlation of an exchangeable pool."""
        k = np.arange(self.n + 1)
        p = float(self.pmf @ k) / self.n
        p2 = float(self.pmf @ (k * (k - 1))) / (self.n * (self.n - 1))
        return (p2 - p * p) / (p * (1 - p))
