"""Iron Triangle Framework: pricing and testing engine."""
from .copula import OneFactor, calibrate_rho, gaussian_default_corr_exact
from .loss_law import LossLaw, count_pmf, poisson_binomial, tranche_payoff
from .pricer import TranchePricer, hazard_from_pd
from .bounds import tranche_bounds, InfeasibleBounds
from .cold_chain import ColdChain, hedge_stats
from .payments import Setting, Scheme, simulate, decomposition, annuity, surv_annuity, gini
