# Day 14: Google Meridian (Getting Started notebook)

Ran `Meridian_Getting_Started.ipynb` (JAX backend, Colab T4 GPU) on Meridian's simulated geo-level dataset.
Sampling took roughly 25 minutes (10 chains, 1,000 adapt, 500 burn-in, 1,000 kept draws).

## 1. Priors
- Meridian puts the prior **on ROI** directly. Every channel gets `LogNormal(0.2, 0.9)`:
  median ROI about 1.2, mean about 1.8, 90% prior range roughly 0.3 to 5.4 (wide, so the data dominates).
- My Day 13 model put priors on the mechanics (adstock decay, half-saturation, shape, channel size);
  ROI was a downstream quantity.
- ROI priors make experiment calibration direct: an incrementality test (Meridian GeoX) is converted
  into a prior on that channel's ROI. In Day 13 I added the experiment as an extra likelihood term instead.

## 2. Adstock and saturation
- The notebook does **not** set them: the model spec is only `ModelSpec(prior=prior, enable_aks=True)`,
  so adstock and saturation run on library defaults.
- Day 12/13: geometric adstock truncated at 8 weeks plus a Hill curve, both written by hand.
- To check in the "Configure the model" docs: the adstock and saturation options, and what `enable_aks`
  does (I believe it selects knots for the baseline time trend, not confirmed from the notebook).

## 3. Data structure
- Geo-level: weekly rows per region (`time`, `geo`).
- KPI = `conversions`, with `revenue_per_conversion` to convert it to revenue for ROI.
- Five paid channels, each with impressions (the media input) and spend (used for ROI and costs).
- One organic channel, two controls (sentiment, competitor sales), a `Promo` non-media treatment,
  and `population`.
- My Day 12 data was one national series with three channels and no controls. Geo-level data gives many
  more observations to separate channel effects.

## 4. Diagnostics
- Health card: **score 99.8, all six checks passed**: convergence (R-hat < 1.2), baseline plausibility,
  Bayesian p-value (0.99), goodness of fit (R2 0.77, MAPE 2.7%), prior-posterior shift (5 of 5 channels),
  calibration score (93.5, no channels flagged).
- R-hat < 1.2 is the notebook's threshold; I used the stricter 1.01.
- One check to run before trusting any MMM: prior-posterior shift, i.e. whether the data moved each
  ROI away from its prior (the same idea as my Day 9 prior sensitivity test).

## 5. Results and optimizer
- Two-page summary: Channel4 had the highest ROI (1.7), Channel0 the highest marginal ROI (0.82).
- Default optimizer = fixed-budget scenario: same $220M total, each channel within +/-30% of historical
  spend. It moved spend from Channel3 (40% to 28%) to Channel4 (22% to 28%) and Channel0 (18% to 24%),
  for about +$7M (+2.5%) incremental revenue at the same budget.
- Explaining it to a marketing team: "Shifting about 12 points of budget out of Channel3 into Channel4
  and Channel0 adds roughly 2.5% incremental revenue for the same spend. Moves are capped at 30% per
  channel because the model is less reliable far from historical spend."
- Other features: flexible-budget scenarios, optimization on hypothetical future data, saving and
  reloading the model, an interactive Scenario Planner dashboard.

## Meridian vs. what I built (Days 12 and 13)

| Aspect | My PyMC model | Meridian |
|---|---|---|
| Data | One national weekly series, 3 channels, simulated | Geo-level weekly panel, 5 paid channels plus organic |
| Media input | Spend (scaled by channel mean) | Impressions as the media variable; spend kept separately for ROI |
| Hierarchy | None | Built around many geos (hierarchical Bayesian design) |
| Adstock / saturation | Geometric (8-week window) and Hill, hand-coded | Library defaults, configurable |
| Priors | On decay, half-saturation, shape, channel size | On ROI per channel |
| Calibration | Experiment added as a likelihood term | Experiment turned into an ROI prior (GeoX) |
| Controls | Trend and two seasonal harmonics only | Controls, non-media treatments (promo), organic media, flexible baseline |
| Diagnostics | R-hat, ESS, divergences and posterior predictive check, run by hand | Automated health card with a 0 to 100 score |
| Outputs | Printed tables and PNG plots | Two-page HTML report, optimizer report, scenario dashboard |
| Optimization | Not yet (Day 15) | Built-in budget optimizer, fixed and flexible scenarios |
| Compute | CPU (nutpie), about 1.5 minutes | GPU (JAX), about 25 minutes |

**What is the same:** a Bayesian model with adstock and saturation, posterior uncertainty, ROI and
marginal ROI, response curves, and calibration with experiments.
