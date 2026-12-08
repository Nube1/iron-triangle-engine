import numpy as np
import pytest
from scipy import stats

from itf import (OneFactor, LossLaw, TranchePricer, ColdChain, Setting, Scheme,
                 annuity, surv_annuity, calibrate_rho, gaussian_default_corr_exact,
                 hedge_stats, poisson_binomial, simulate, tranche_bounds,
                 InfeasibleBounds, gini)
from itf.bounds import Bounds

RNG = lambda s=0: np.random.default_rng(s)


# ------------------------------------------------------------ Layer 0: copula
def test_independence_at_rho0():
    D = OneFactor(0.0).sample_defaults(np.full(2, 0.2), 400_000, RNG())
    c = np.corrcoef(D.T)[0, 1]
    assert abs(c) < 0.01


def test_prop1_closed_form_matches_quadrature():
    for p, r in [(0.08, 0.12), (0.02, 0.3), (0.3, 0.5)]:
        assert OneFactor(r).default_corr(p) == pytest.approx(
            gaussian_default_corr_exact(p, r), abs=2e-5)


def test_prop1_manuscript_value():
    assert gaussian_default_corr_exact(0.08, 0.12) == pytest.approx(0.0404, abs=1e-4)


def test_prop1_condition_holds_for_every_pd():
    # phi(a)^2 / (Phi(a)(1-Phi(a))) <= 2/pi < 1 for all a
    a = np.linspace(-10, 10, 20001)
    ratio = stats.norm.pdf(a) ** 2 / (stats.norm.cdf(a) * stats.norm.sf(a))
    assert ratio.max() == pytest.approx(2 / np.pi, rel=1e-6)


def test_t_copula_one_W_per_scenario():
    # With one W per scenario the t-model has positive default correlation
    # even at rho=0; a W drawn per name would make names independent.
    t0 = OneFactor(0.0, nu=4)
    assert t0.default_corr(0.08) > 0.05
    D = t0.sample_defaults(np.full(2, 0.08), 400_000, RNG(3))
    assert np.corrcoef(D.T)[0, 1] == pytest.approx(t0.default_corr(0.08), abs=0.01)
    # at the same ASSET correlation the t-model has the fatter pool tail
    pds = np.full(50, 0.02)
    lg = LossLaw.from_model(OneFactor(0.2), pds)
    lt = LossLaw.from_model(OneFactor(0.2, nu=4), pds)
    assert lt.cvar(0.99) > lg.cvar(0.99)
    assert OneFactor(0.2, 4).tail_dependence() > 0 == OneFactor(0.2).tail_dependence()


def test_calibration_matches_default_correlation():
    for nu in (None, 6):
        m = OneFactor(calibrate_rho(0.02, 0.10, nu), nu)
        assert LossLaw.from_model(m, np.full(50, 0.02)).default_corr() == pytest.approx(0.10, abs=1e-3)


# ---------------------------------------------------------- Layer 1: loss law
def test_poisson_binomial_reduces_to_binomial():
    pmf = poisson_binomial(np.full(30, 0.1))
    assert np.allclose(pmf, stats.binom.pmf(np.arange(31), 30, 0.1))


@pytest.mark.parametrize("nu", [None, 5])
def test_exact_law_matches_monte_carlo(nu):
    m = OneFactor(0.2, nu)
    pds = np.linspace(0.04, 0.12, 20)
    law = LossLaw.from_model(m, pds)
    D = m.sample_defaults(pds, 300_000, RNG(1)).sum(1)
    mc = np.bincount(D, minlength=21) / D.size
    se = np.sqrt(mc * (1 - mc) / D.size) + 1e-6
    assert np.all(np.abs(law.pmf - mc) < 5 * se)


def test_tranches_conserve_expected_loss():
    law = LossLaw.from_model(OneFactor(0.12), np.full(50, 0.08))
    pts = [0, 0.03, 0.07, 0.15, 0.3, 1.0]
    tot = sum(law.tranche_el(a, d) for a, d in zip(pts[:-1], pts[1:]))
    assert tot == pytest.approx(law.mean(), rel=1e-12)


def test_rho_limits():
    pds = np.full(20, 0.08)
    # equity ETL falls with correlation toward its comonotone limit PD
    etl = [LossLaw.from_model(OneFactor(r), pds).tranche_etl(0, 0.05) for r in (0, .5, .99)]
    assert etl[0] > etl[1] > etl[2] and etl[2] == pytest.approx(0.08, abs=0.03)
    lo = LossLaw.from_model(OneFactor(0.0), pds)
    assert np.allclose(lo.pmf, stats.binom.pmf(np.arange(21), 20, 0.08))


def test_cvar_dominates_var_and_mean():
    law = LossLaw.from_model(OneFactor(0.2), np.full(40, 0.05))
    assert law.mean() <= law.var_q(0.95) <= law.cvar(0.95)


# -------------------------------------------------------- Layer 2: pricing
def test_credit_triangle():
    # lgd=1 so the premium base equals surviving notional, as in a CDS
    h = 0.02
    pr = TranchePricer.build(OneFactor(0.3), np.full(25, h), 5, freq=12, lgd=1.0)
    assert pr.spread(0, 1) == pytest.approx(h, rel=0.005)


def test_protection_legs_add_up():
    pr = TranchePricer.build(OneFactor(0.15), np.full(30, 0.01), 10, lgd=1.0)
    pts = [0, 0.05, 0.15, 0.35, 1.0]
    parts = sum(pr.legs(a, d)[0] for a, d in zip(pts[:-1], pts[1:]))
    assert parts == pytest.approx(pr.legs(0, 1)[0], rel=1e-10)


def test_seniority_orders_spreads():
    pr = TranchePricer.build(OneFactor(0.15), np.full(30, 0.01), 10, lgd=1.0)
    s = [pr.spread(a, d) for a, d in [(0, .05), (.05, .15), (.15, .35), (.35, 1)]]
    assert all(x > y for x, y in zip(s[:-1], s[1:]))


def test_riskless_note_pays_par_yield():
    r = 0.04
    pr = TranchePricer.build(OneFactor(0.1), np.full(10, 1e-12), 5, freq=1, r=r)
    B = np.exp(-r * np.arange(1, 6))
    assert pr.funded_coupon(0.3, 1) == pytest.approx((1 - B[-1]) / B.sum(), rel=1e-8)
    assert pr.spread(0.3, 1) == pytest.approx(0, abs=1e-12)


# --------------------------------------------------------- Layer 3: bounds
@pytest.mark.parametrize("nu", [None, 10])
def test_bounds_bracket_copula_prices(nu):
    n, p, rd = 20, 0.08, 0.04
    m = OneFactor(calibrate_rho(p, rd, nu), nu)
    law = LossLaw.from_model(m, np.full(n, p))
    for A, D in [(0, .05), (.05, .15), (.15, 1)]:
        for cls in ("mixture", "exchangeable"):
            b = tranche_bounds(n, p, A, D, rho_d=rd, cls=cls)
            assert b.contains(law.tranche_el(A, D), tol=1e-6)


def test_information_tightens_bounds():
    n, p = 20, 0.08
    free = tranche_bounds(n, p, .05, .15, cls="exchangeable")
    mix = tranche_bounds(n, p, .05, .15, cls="mixture")
    pin = tranche_bounds(n, p, .05, .15, rho_d=0.04, cls="mixture")
    assert free.lower <= mix.lower <= pin.lower
    assert pin.upper <= mix.upper <= free.upper


def test_bounds_detect_infeasible_information():
    # default correlation below -1/(n-1) is impossible for an exchangeable pool
    with pytest.raises(InfeasibleBounds):
        tranche_bounds(20, 0.08, 0, .05, rho_d=-0.5, cls="exchangeable")
    with pytest.raises(InfeasibleBounds):
        tranche_bounds(20, 0.08, 0, .05, rho_d=-0.01, cls="mixture")  # mixtures have rho_D >= 0


def test_comonotone_upper_bound_for_senior():
    # with no dependence information the senior tranche's worst case is
    # all-or-nothing failure: E = p * (1 - A)
    b = tranche_bounds(20, 0.08, 0.3, 1.0, cls="exchangeable")
    assert b.upper == pytest.approx(0.08 * 0.7, rel=1e-9)


# ---------------------------------------------------- cold chain (Prop. 4)
def test_hedge_effectiveness_never_exceeds_rho2():
    for corr in (0.6, 0.85, 0.95):
        cc = ColdChain(log_corr=corr)
        for trig in (6, 10, 14):
            s = cc.evaluate(trig, n=200_000)
            assert s["HE"] <= s["rho2"] + 1e-12


def test_perfect_index_perfect_hedge():
    s = ColdChain(log_corr=1.0).evaluate(10.0, n=100_000)
    assert s["HE"] == pytest.approx(1.0)


# -------------------------------------------------- payments (Prop. 3)
def test_prop3_manuscript_numbers():
    A_m = surv_annuity(0.08, 15, 1.8, 12.4)
    A_p = surv_annuity(0.095, 15, 1.8, 12.4)
    assert A_m == pytest.approx(6.079, abs=1e-3)
    assert A_p == pytest.approx(5.664, abs=1e-3)
    assert 3.5e6 / A_m == pytest.approx(575_780, abs=1)
    assert 1 - A_p / A_m == pytest.approx(0.068, abs=5e-4)


def test_rate_parity_no_saving_any_scheme():
    st = Setting(r_p=0.08, r_m=0.08, k_sd=0, lam_sd=0, enrol=(1,))
    pv = {k: simulate(st, Scheme(k, k), N=40_000).pv.mean()
          for k in ("lump", "installment", "warranty")}
    assert pv["installment"] == pytest.approx(pv["lump"], rel=1e-12)
    assert pv["warranty"] == pytest.approx(pv["lump"], rel=0.01)


def test_fair_pcd_does_not_lower_expected_cost():
    st = Setting(cold=ColdChain(), enrol=(5,))
    base = simulate(st, Scheme("lump", "lump"), N=40_000).pv.mean()
    hedged = simulate(st, Scheme("pcd", "lump", pcd_trigger=10.0), N=40_000).pv.mean()
    loaded = simulate(st, Scheme("pcd", "lump", pcd_trigger=10.0, pcd_loading=0.3),
                      N=40_000).pv.mean()
    se = 3.5e6 * np.sqrt(0.01 / 200_000)   # generous: payout noise per patient
    assert abs(hedged - base) < 2e4 and loaded > hedged


def test_gini_properties():
    assert gini(np.ones(10)) == pytest.approx(0)
    assert gini(np.r_[1, np.zeros(9)]) == pytest.approx(0.9)


def test_warranty_success_premium_bound():
    # if the therapy never wanes the payer pays c* for the full contract:
    # PV = V0 a(r_p) / A(r_m) > V0 whenever durability risk was priced in
    st = Setting(lam0=12.4, k_sd=0, lam_sd=0, F=0, enrol=(1,))
    res = simulate(st, Scheme("w", "warranty"), N=20_000)
    cap = 3.5e6 * annuity(0.095, 15) / surv_annuity(0.08, 15, 1.8, 12.4)
    assert res.pv.max() == pytest.approx(cap, rel=1e-9)
    assert cap > 4.5e6


def test_staggered_enrolment_pv_is_per_patient():
    a = simulate(Setting(enrol=(1,), k_sd=0, lam_sd=0, F=0), Scheme("l", "lump"), N=100).pv
    b = simulate(Setting(enrol=(1,) * 5, k_sd=0, lam_sd=0, F=0), Scheme("l", "lump"), N=100).pv
    assert a.mean() == pytest.approx(3.5e6) and b.mean() == pytest.approx(3.5e6)


def test_instalment_beats_warranty_when_payer_rate_higher():
    # Proposition: for decreasing S and r_p > r_m,
    # A(r_p)/A(r_m) >= a(r_p)/a(r_m), so a plain instalment saves at least as much
    for k, lam in [(1.8, 12.4), (0.8, 5), (3, 30)]:
        for rp, rm in [(.095, .08), (.15, .05)]:
            w = surv_annuity(rp, 15, k, lam) / surv_annuity(rm, 15, k, lam)
            i = annuity(rp, 15) / annuity(rm, 15)
            assert w >= i - 1e-12


def test_manufacturer_exit_only_hurts_rebate_contracts():
    base = dict(enrol=(5,), k_sd=0, lam_sd=0)
    for kind in ("installment", "warranty"):
        a = simulate(Setting(**base), Scheme(kind, kind), N=20_000).pv.mean()
        b = simulate(Setting(exit_hazard=0.2, **base), Scheme(kind, kind), N=20_000).pv.mean()
        assert a == pytest.approx(b)
    a = simulate(Setting(**base), Scheme("r", "rebate"), N=20_000).pv.mean()
    b = simulate(Setting(exit_hazard=0.2, **base), Scheme("r", "rebate"), N=20_000).pv.mean()
    assert b > a


def test_rebate_priced_to_participation_constraint():
    from itf.payments import rebate_price
    st = Setting(r_p=0.08, r_m=0.08, k_sd=0, lam_sd=0, F=0, enrol=(1,))
    pv = simulate(st, Scheme("r", "rebate"), N=200_000).pv.mean()
    assert pv == pytest.approx(3.5e6, rel=0.01)       # rate parity: no saving
    assert rebate_price(3.5e6, .08, 15, 1.8, 12.4) > 3.5e6


def test_expected_survival_pricing_meets_participation_constraint():
    # random durability: priced on E[S(t)], the seller's expected PV is V0
    st = Setting(r_p=0.08, r_m=0.08, F=0, enrol=(1,))
    for kind in ("warranty", "rebate"):
        pv = simulate(st, Scheme(kind, kind), N=200_000).pv.mean()
        assert pv == pytest.approx(3.5e6, rel=0.005)


def test_nominal_pricing_misses_participation_constraint():
    st = Setting(r_p=0.08, r_m=0.08, F=0, enrol=(1,), pricing="nominal")
    pv = simulate(st, Scheme("w", "warranty"), N=200_000).pv.mean()
    assert abs(pv / 3.5e6 - 1) > 0.002


def test_total_outlay_includes_waiting_patients_on_factor():
    st = Setting(enrol=(5,) * 10, k_sd=0, lam_sd=0)
    r = simulate(st, Scheme("l", "lump"), N=200)
    # year 0: 5 treated (5 x V0) plus 45 waiting on factor
    assert r.outlay[0, 0] == pytest.approx(5 * 3.5e6 + 45 * 120_000)
    assert r.therapy[0, 0] == pytest.approx(5 * 3.5e6)
    assert np.all(r.outlay >= r.therapy - 1e-6)


def test_waiting_factor_does_not_enter_enpc():
    a = simulate(Setting(enrol=(5,) * 10), Scheme("l", "lump"), N=2000).pv.mean()
    b = simulate(Setting(enrol=(5,) * 10, pretreatment_factor=False), Scheme("l", "lump"), N=2000).pv.mean()
    assert a == pytest.approx(b)


def test_exit_priced_rebate_meets_participation_with_exit():
    # with refunds lost on exit, the exit-priced rebate gives the seller V0
    from itf.payments import rebate_price_priced
    st = Setting(r_p=0.08, r_m=0.08, F=0, enrol=(1,), exit_hazard=0.1, k_sd=0, lam_sd=0)
    pv = simulate(st, Scheme("r", "rebate", price_exit=True), N=200_000).pv.mean()
    assert pv == pytest.approx(3.5e6, rel=0.005)
    assert rebate_price_priced(st, .08, 15, 0.1) < rebate_price_priced(st, .08, 15, 0.0)


def test_queue_respects_ceiling_and_treats_everyone():
    from itf.payments import queue
    for kind in ("lump", "installment", "warranty"):
        q = queue(Setting(), Scheme(kind, kind), ceiling=25e6)
        assert q["untreated"] == 0 and sum(q["per_year"]) == 50
    # a lump sum can treat at most floor((25M - 45 x F)/(V0 - F)) patients in year 0
    q = queue(Setting(), Scheme("l", "lump"), ceiling=25e6)
    assert q["per_year"][0] == int((25e6 - 50 * 120e3) // (3.5e6 - 120e3))


def test_cure_risk_pool_is_fair_on_average():
    from itf.payments import cure_risk_pool
    G, ratio = cure_risk_pool(Setting(), 0.058, N=40_000)
    assert ratio.mean() == pytest.approx(1.0, abs=0.01)


def test_admin_and_fixed_costs_enter_enpc():
    base = simulate(Setting(enrol=(10,)), Scheme("l", "lump"), N=2000).pv.mean()
    a = simulate(Setting(enrol=(10,), admin_cost=50e3), Scheme("l", "lump"), N=2000).pv.mean()
    f = simulate(Setting(enrol=(10,)), Scheme("l", "lump", fixed_cost=1e6), N=2000).pv.mean()
    assert a - base == pytest.approx(50e3) and f - base == pytest.approx(1e5)


def test_exit_access_bounds():
    from itf.payments import exit_access
    a = exit_access([50], 0.1)
    assert a["expected_treated"] == pytest.approx(50) and a["P_all_treated"] == 1
    b = exit_access([5] * 10, 0.1)
    assert b["expected_treated"] < 50 and b["P_all_treated"] == pytest.approx(np.exp(-0.9))


def test_cure_risk_rate_rises_with_price_of_risk():
    from itf.payments import cure_risk_rate
    r0, _ = cure_risk_rate(Setting(), 0.058, 0.0, N=5000)
    r1, sd = cure_risk_rate(Setting(), 0.058, 0.5, N=5000)
    assert r0 == pytest.approx(0.058, abs=1e-6) and r1 > r0 and sd > 0
