"""One-factor latent-variable models for joint therapy failure.

Name i fails when X_i <= F^{-1}(p_i), where F is the marginal law of X_i.

Gaussian:  X_i = sqrt(rho) Z + sqrt(1-rho) e_i
Student t: X_i = sqrt(nu/W) (sqrt(rho) Z + sqrt(1-rho) e_i),  W ~ chi2(nu)

Both are conditionally independent given the scenario (Z, W), which is what
lets loss_law.py compute the pool loss distribution exactly by quadrature
instead of Monte Carlo.  One W is drawn per scenario, not per name; a W per
name would give a different (and wrong) model.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import special, stats
from scipy.optimize import brentq


@dataclass(frozen=True)
class OneFactor:
    rho: float              # asset (latent) correlation
    nu: float | None = None  # None -> Gaussian; otherwise t with nu d.o.f.

    def __post_init__(self):
        if not 0.0 <= self.rho < 1.0:
            raise ValueError("rho must lie in [0, 1)")
        if self.nu is not None and self.nu <= 0:
            raise ValueError("nu must be positive")

    @property
    def name(self) -> str:
        return "Gaussian" if self.nu is None else f"t(nu={self.nu:g})"

    # ---------------------------------------------------------------- nodes
    def nodes(self, m_z: int = 96, m_w: int = 48):
        """Quadrature nodes (z, w) and weights summing to one.

        Z: Gauss-Hermite (probabilists').  W ~ chi2(nu): generalised
        Gauss-Laguerre in u = W/2.  For the Gaussian model w is a dummy.
        """
        z, wz = special.roots_hermitenorm(m_z)
        wz = wz / wz.sum()
        if self.nu is None:
            return z, np.ones(1), wz[:, None]
        u, wu = special.roots_genlaguerre(m_w, self.nu / 2 - 1)
        wu = wu / wu.sum()
        return z, 2 * u, wz[:, None] * wu[None, :]

    # --------------------------------------------------- conditional default
    def threshold(self, p):
        p = np.asarray(p, float)
        return stats.norm.ppf(p) if self.nu is None else stats.t.ppf(p, self.nu)

    def cond_pd(self, p, z, w=None):
        """P(X_i <= F^{-1}(p) | Z=z, W=w); broadcasts over p, z, w."""
        c = self.threshold(p)
        if self.nu is not None:
            c = c * np.sqrt(np.asarray(w, float) / self.nu)
        return stats.norm.cdf((c - np.sqrt(self.rho) * z) / np.sqrt(1 - self.rho))

    # ------------------------------------------------------------ sampling
    def sample_defaults(self, p, n_scen, rng):
        """Monte Carlo default indicators, shape (n_scen, n_names)."""
        p = np.asarray(p, float)
        z = rng.standard_normal((n_scen, 1))
        e = rng.standard_normal((n_scen, p.size))
        x = np.sqrt(self.rho) * z + np.sqrt(1 - self.rho) * e
        if self.nu is not None:
            w = rng.chisquare(self.nu, size=(n_scen, 1))   # one W per scenario
            x = x * np.sqrt(self.nu / w)
        return x <= self.threshold(p)

    # -------------------------------------------------- dependence summaries
    def tail_dependence(self) -> float:
        """Coefficient of (lower) tail dependence of any pair of latents."""
        if self.nu is None or self.rho == 0:
            return 0.0
        nu, r = self.nu, self.rho
        return float(2 * stats.t.cdf(-np.sqrt((nu + 1) * (1 - r) / (1 + r)), nu + 1))

    def joint_pd(self, p: float) -> float:
        """P(two given names both fail) for common marginal p."""
        z, w, wt = self.nodes()
        q = self.cond_pd(p, z[:, None], w[None, :])
        return float((wt * q**2).sum())

    def default_corr(self, p: float) -> float:
        """Correlation of default indicators (Proposition 1, any model)."""
        return (self.joint_pd(p) - p * p) / (p * (1 - p))


def gaussian_default_corr_exact(p: float, rho: float) -> float:
    """Proposition 1 closed form, via the bivariate normal cdf."""
    a = stats.norm.ppf(p)
    cov = [[1.0, rho], [rho, 1.0]]
    p2 = stats.multivariate_normal(mean=[0, 0], cov=cov).cdf([a, a])
    return (p2 - p * p) / (p * (1 - p))


def calibrate_rho(p: float, rho_d: float, nu: float | None = None) -> float:
    """Asset correlation that reproduces a target default correlation.

    Copulas must be compared at the same default correlation; otherwise a
    difference in tail measures mixes tail dependence with plain correlation.
    """
    f = lambda r: OneFactor(r, nu).default_corr(p) - rho_d
    lo = 0.0 if nu is None else 1e-9
    # A t-copula has positive default correlation even at rho=0 (common W).
    if f(lo) > 0:
        raise ValueError(
            f"{OneFactor(0, nu).name} already exceeds rho_D={rho_d} at rho=0")
    return brentq(f, lo, 0.999, xtol=1e-10)
