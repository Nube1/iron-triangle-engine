# Iron Triangle engine

A pricing and testing engine for financing one-time haemophilia gene therapies in low- and middle-income countries. It checks the claims in *The Iron Triangle of Cure* and replaces the single-copula simulation with exact loss laws and model-free price bounds. It also adds a decomposition that attributes each part of the saving to a specific step.

## Modules

| module | what it does |
|---|---|
| `itf/copula.py` | One-factor Gaussian and Student-t models of joint therapy failure. Gives tail dependence, implied default correlation (Proposition 1), and calibration to a target default correlation. |
| `itf/loss_law.py` | Exact pool-loss distribution by conditional independence and quadrature, with no simulation noise. Gives tranche expected loss, exhaustion probability, retained fraction and CVaR. |
| `itf/pricer.py` | Multi-period tranche pricing: protection leg, risky PV01, fair spread, upfront, funded-note coupon. |
| `itf/bounds.py` | Linear programmes that bound tranche expected loss over every one-factor model, or over every exchangeable law, given the failure probability and a default-correlation point or band. |
| `itf/cold_chain.py` | The parametric cold-chain derivative with explicit basis risk, and the hedge-effectiveness bound (Proposition 4). |
| `itf/payments.py` | Payer cash flows under six schemes: lump sum, instalments, outcome-based annuity, lump sum with outcome rebate (priced to the participation constraint, lost on manufacturer exit), and CCO-funded versions, plus the PCD. Uses common random numbers, ENPC, CVaR, Gini, peak outlay and budget-ceiling breach, and the sequential decomposition. |

## Run

```bash
pip install -r requirements.txt
python -m pytest -q          # 40 tests
python scripts/run_all.py        # writes results/RESULTS.md
python scripts/paper_numbers.py  # every number in the manuscript -> results/paper_numbers.json
python scripts/make_figures.py   # Figures 1 and 2 -> results/figures/
```

## Tests and what each guards against

- Independence at zero correlation. The closed form of Proposition 1 must agree with quadrature.
- The t-model must draw one W per scenario, not one per name.
- The exact loss law must match Monte Carlo within 5 standard errors (Gaussian and t).
- Tranche expected losses must add up to the pool's expected loss. This catches the common error of quoting tranche loss against pool notional instead of tranche notional.
- Pricing checks: the credit triangle; protection legs adding up across tranches; spreads ordered by seniority; a riskless note paying the par yield.
- Bounds must contain every copula price, tighten as information is added, and flag impossible inputs.
- Hedge effectiveness must never exceed the squared correlation; a perfect index must give a perfect hedge.
- The manuscript's Proposition 3 numbers. At equal discount rates, no payment scheme may save money.
- A fairly priced hedge must not lower expected cost.
- The warranty's success premium has an exact cap.

## Licence

MIT
