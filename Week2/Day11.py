import os
from pathlib import Path

# Move to the project root (the folder that contains data/), wherever this script is saved.
for p in [Path(__file__).resolve().parent, *Path(__file__).resolve().parents]:
    if (p / "data").exists():
        os.chdir(p)
        break

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

season = "sin1 + cos1 + sin2 + cos2 + trend"
base_terms = ("ln_price + ln_price_x_promo + promo_flag + display_share + mailer_share"
              f" + ln_sib_price + ln_comp_price + {season}")
NAMES = ["ln_price", "ln_price_x_promo", "promo_flag", "display_share", "mailer_share",
         "promo_lag1", "promo_lag2"]
COGS_LIST = [0.40, 0.50, 0.55, 0.60, 0.65]
rng = np.random.default_rng(42)


def ci(x, fmt="{:,.1f}"):
    lo, hi = np.quantile(x, [0.025, 0.975])
    return f"{fmt.format(np.mean(x))}  [{fmt.format(lo)}, {fmt.format(hi)}]"


def group_ds(idata, group="posterior"):
    g = idata[group]
    return g.dataset if hasattr(g, "dataset") else g


def posterior_predictive_check(m):
    """Bayesian Model A (Day 9): simulate data from the fitted model and compare with the real data."""
    import bambi as bmb
    d = m.copy()
    d["PRODUCT_ID"] = d["PRODUCT_ID"].astype(str)
    weak = bmb.Prior("Normal", mu=0, sigma=2)
    priors = {v: weak for v in ["ln_price", "ln_price_x_promo", "promo_flag", "display_share",
                                "mailer_share", "ln_sib_price", "ln_comp_price"]}
    priors["sigma"] = bmb.Prior("HalfNormal", sigma=1)
    model = bmb.Model(f"ln_units ~ {base_terms} + (1|PRODUCT_ID)", d, priors=priors)
    idata = model.fit(inference_method="nutpie", draws=1000, tune=1000, chains=4,
                      target_accept=0.9, random_seed=42)
    model.predict(idata, kind="response")
    yrep = group_ds(idata, "posterior_predictive")["ln_units"].values
    yrep = yrep.reshape(-1, yrep.shape[-1])                       # (draws, observations)
    y = d["ln_units"].values

    lo, hi = np.quantile(yrep, [0.025, 0.975], axis=0)
    print("\n=== Posterior predictive check ===")
    print("share of observed values inside the 95% predictive interval:",
          round(float(((y >= lo) & (y <= hi)).mean()), 3), "(want about 0.95)")

    def skew(a):
        a = np.asarray(a)
        return ((a - a.mean(axis=-1, keepdims=True)) ** 3).mean(axis=-1) / a.std(axis=-1) ** 3
    stats = {"mean": lambda a: a.mean(axis=-1), "sd": lambda a: a.std(axis=-1),
             "min": lambda a: a.min(axis=-1), "max": lambda a: a.max(axis=-1), "skewness": skew}
    print("statistic | observed | simulated mean | Bayesian p-value (near 0 or 1 = model misses this feature)")
    for name, f in stats.items():
        obs, sim = float(f(y)), f(yrep)
        print(f"{name:9s} | {obs:8.3f} | {sim.mean():14.3f} | {float((sim >= obs).mean()):.3f}")


def main():
    m = pd.read_csv("data/model_table_v2.csv").sort_values(["PRODUCT_ID", "WEEK_NO"]).reset_index(drop=True)

    # ---------- 1. Lagged promo terms: did earlier promos reduce sales in the following weeks? ----------
    flag = m.set_index(["PRODUCT_ID", "WEEK_NO"]).promo_flag
    for k in (1, 2):
        idx = pd.MultiIndex.from_arrays([m.PRODUCT_ID, m.WEEK_NO - k])
        m[f"promo_lag{k}"] = flag.reindex(idx).fillna(0).values   # missing week = not on promo

    def fit(terms):
        return smf.ols(f"ln_units ~ {terms} + C(PRODUCT_ID)", data=m).fit(
            cov_type="cluster", cov_kwds={"groups": m.PRODUCT_ID})

    res0 = fit(base_terms)
    res = fit(base_terms + " + promo_lag1 + promo_lag2")
    print("regular elasticity without / with lags:", round(res0.params["ln_price"], 3), "/",
          round(res.params["ln_price"], 3))
    for k in ("promo_lag1", "promo_lag2"):
        lo, hi = res.conf_int().loc[k]
        print(f"{k}: coef {res.params[k]:.3f} (about {(np.exp(res.params[k]) - 1) * 100:+.1f}% volume) "
              f"| 95% CI [{lo:.3f}, {hi:.3f}] | p = {res.pvalues[k]:.3f}")
    t = res.t_test("promo_lag1 + promo_lag2 = 0")
    print("combined post-promo effect (lag1 + lag2):", round(float(t.effect[0]), 3), "| p =",
          round(float(t.pvalue), 3), "(negative = pull-forward)")

    # ---------- 2. Net uplift: in-week gain minus the post-promo dip ----------
    # Draw coefficients from the clustered covariance (more honest than the Bayesian intervals).
    mean = res.params[NAMES].values
    cov = res.cov_params().loc[NAMES, NAMES].values
    D = rng.multivariate_normal(mean, cov, size=4000)
    b = {n: D[:, i][:, None] for i, n in enumerate(NAMES)}

    promo = m[m.promo_flag == 1].reset_index(drop=True)
    typ = m[m.promo_flag == 0].groupby("PRODUCT_ID")[["display_share", "mailer_share"]].mean()
    d_typ = promo.PRODUCT_ID.map(typ.display_share).fillna(0).values[None, :]
    m_typ = promo.PRODUCT_ID.map(typ.mailer_share).fillna(0).values[None, :]
    delta = (b["ln_price"] * (promo.ln_price - np.log(promo.base_price)).values[None, :]
             + b["ln_price_x_promo"] * promo.ln_price.values[None, :]
             + b["promo_flag"]
             + b["display_share"] * (promo.display_share.values[None, :] - d_typ)
             + b["mailer_share"] * (promo.mailer_share.values[None, :] - m_typ))
    units = promo.units.values[None, :]
    base_units = units / np.exp(delta)
    incr = (units - base_units).sum(axis=1)                       # in-week incremental units

    # post-promo dip, measured on the weeks that follow a promo
    f = np.exp(b["promo_lag1"] * m.promo_lag1.values[None, :] + b["promo_lag2"] * m.promo_lag2.values[None, :])
    lost = m.units.values[None, :] * (1 / f - 1)                  # units not sold because of earlier promos
    dip = lost.sum(axis=1)

    print(f"\nPromo events: {len(promo)} | weeks following a promo: {int(((m.promo_lag1 + m.promo_lag2) > 0).sum())}")
    print("in-week incremental units:", ci(incr))
    print("units lost in following weeks (pull-forward):", ci(dip))
    print("pull-forward as % of in-week gain:", ci(dip / incr * 100))
    print("net incremental units:", ci(incr - dip))

    # ---------- 3. Break-even COGS with and without the dip ----------
    A_in = (units * promo.asp.values[None, :] - base_units * promo.base_price.values[None, :]).sum(axis=1)
    B_in = (promo.base_price.values[None, :] * (units - base_units)).sum(axis=1)
    L = (lost * m.base_price.values[None, :]).sum(axis=1)         # margin base at stake in the dip
    print("\nbreak-even COGS ratio, in-week only:", ci(A_in / B_in * 100), "%")
    print("break-even COGS ratio, net of pull-forward:", ci((A_in - L) / (B_in - L) * 100), "%")
    print("\nTotal profit ($) at different cost ratios, net of pull-forward")
    for c in COGS_LIST:
        print(f"COGS {c:.0%}: {ci((A_in - L) - c * (B_in - L))}")

    # ---------- 4. Posterior predictive check (needs Bambi; skipped if it errors) ----------
    try:
        posterior_predictive_check(m)
    except Exception as e:
        print("\n(posterior predictive check skipped:", type(e).__name__, e, ")")

    # ---------- Notes (fill in) ----------
    # Lag coefficients: ... Combined effect: ... (p = ...)
    # Pull-forward = ...% of in-week gain; break-even COGS moves from ~55% to ...
    # PPC: coverage ..., misses ... (skew / min?)


if __name__ == "__main__":
    main()