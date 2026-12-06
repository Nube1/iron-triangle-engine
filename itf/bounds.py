"""Model-free bounds on tranche prices.

No market quotes exist for gene-therapy pools, so there is nothing to
calibrate a copula to.  What one can say is how far a tranche's expected
loss can move over *every* dependence structure consistent with what is
known.  Each bound is a linear programme.

Two classes of admissible laws for an exchangeable pool of n equal names
with common failure probability p:

  "exchangeable"  any law of the failure count K on {0..n} with E[K] = n p.
                  (Every such law is attained by randomly relabelling names,
                  so this is exactly the Frechet class for symmetric payoffs.)
  "mixture"       laws of the form K | P ~ Binomial(n, P), P ~ mu on [0, 1].
                  By de Finetti this is every one-factor (conditionally iid)
                  model: Gaussian, t, Clayton, Vasicek, beta-binomial, ...

Optional information: the pairwise default correlation rho_D, either as a
point or as a band [lo, hi].  It enters linearly through
E[K(K-1)] = n(n-1) (p^2 + rho_D p(1-p))   (or E[P^2] for mixtures).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog
from scipy.stats import binom

from .loss_law import tranche_payoff


class InfeasibleBounds(ValueError):
    pass


@dataclass
class Bounds:
    lower: float
    upper: float
    lower_law: np.ndarray    # extremal pmf of K attaining the lower bound
    upper_law: np.ndarray

    def contains(self, x: float, tol: float = 1e-9) -> bool:
        return self.lower - tol <= x <= self.upper + tol


def _band(rho_d):
    if rho_d is None:
        return None
    if np.isscalar(rho_d):
        return float(rho_d), float(rho_d)
    lo, hi = rho_d
    return float(lo), float(hi)


def tranche_bounds(n: int, p: float, A: float, D: float, lgd: float = 1.0,
                   rho_d=None, cls: str = "mixture", grid: int = 801) -> Bounds:
    """Bounds on E[tranche loss] (fraction of pool notional)."""
    if not 0 < p < 1:
        raise InfeasibleBounds("p must lie in (0, 1)")
    k = np.arange(n + 1)
    f = tranche_payoff(lgd * k / n, A, D)
    band = _band(rho_d)

    if cls == "exchangeable":
        # variables: q_k
        M = np.eye(n + 1)                     # law of K = q
        c = f
        A_eq = [np.ones(n + 1), k.astype(float)]
        b_eq = [1.0, n * p]
        A_ub, b_ub = [], []
        if band is not None:
            m2 = (k * (k - 1)).astype(float)
            lo2 = n * (n - 1) * (p * p + band[0] * p * (1 - p))
            hi2 = n * (n - 1) * (p * p + band[1] * p * (1 - p))
            A_ub += [m2, -m2]
            b_ub += [hi2, -lo2]
    elif cls == "mixture":
        pg = np.linspace(0, 1, grid)
        M = binom.pmf(k[:, None], n, pg[None, :])   # (n+1, grid): law of K
        c = f @ M
        A_eq = [np.ones(grid), pg]
        b_eq = [1.0, p]
        A_ub, b_ub = [], []
        if band is not None:
            lo2 = p * p + band[0] * p * (1 - p)
            hi2 = p * p + band[1] * p * (1 - p)
            A_ub += [pg**2, -pg**2]
            b_ub += [hi2, -lo2]
    else:
        raise ValueError("cls must be 'exchangeable' or 'mixture'")

    kw = dict(A_eq=np.array(A_eq), b_eq=np.array(b_eq), bounds=(0, None),
              method="highs")
    if A_ub:
        kw.update(A_ub=np.array(A_ub), b_ub=np.array(b_ub))
    lo = linprog(c, **kw)
    hi = linprog(-c, **kw)
    if lo.status != 0 or hi.status != 0:
        raise InfeasibleBounds(f"no admissible law: {lo.message}")
    law = lambda x: M @ x if cls == "mixture" else x
    return Bounds(float(lo.fun), float(-hi.fun), law(lo.x), law(hi.x))
