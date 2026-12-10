import os
from pathlib import Path

# Move to the project root (the folder that contains data/), wherever this script is saved.
for p in [Path(__file__).resolve().parent, *Path(__file__).resolve().parents]:
    if (p / "data").exists():
        os.chdir(p)
        break

import numpy as np
import pandas as pd
import bambi as bmb
import arviz as az
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

season = "sin1 + cos1 + sin2 + cos2 + trend"
common = ("ln_price + ln_price_x_promo + promo_flag + display_share + mailer_share"
          f" + ln_sib_price + ln_comp_price + {season}")
COEFS = ["ln_price", "ln_price_x_promo", "promo_flag", "display_share", "mailer_share",
         "ln_sib_price", "ln_comp_price"]

FIT = dict(inference_method="nutpie", random_seed=42)   # nutpie needs no C++ compiler


def group_ds(idata, group="posterior"):
    """Return an xarray Dataset for a group, for both old (InferenceData) and new (DataTree) ArviZ."""
    g = idata[group]
    return g.dataset if hasattr(g, "dataset") else g


def convergence_report(idata, label):
    post = group_ds(idata)
    rhat = float(az.rhat(post).to_dataarray().max())
    ess = float(az.ess(post).to_dataarray().min())
    div = int(group_ds(idata, "sample_stats")["diverging"].sum())
    print(f"[{label}] max R-hat: {rhat:.3f} (want < 1.01) | min bulk ESS: {ess:.0f} (want > 400)"
          f" | divergences: {div} (want 0)")
    rh, es = az.rhat(post), az.ess(post)
    worst_r = sorted(((v, float(rh[v].max())) for v in rh.data_vars), key=lambda t: -t[1])[:3]
    worst_e = sorted(((v, float(es[v].min())) for v in es.data_vars), key=lambda t: t[1])[:3]
    print("worst R-hat:", worst_r, "| worst ESS:", worst_e)


def coef_table(idata, names):
    post = group_ds(idata)
    rh, es = az.rhat(post), az.ess(post)
    rows = []
    for v in names:
        x = post[v].values.ravel()
        lo, hi = np.quantile(x, [0.025, 0.975])
        rows.append({"param": v, "mean": x.mean(), "sd": x.std(), "2.5%": lo, "97.5%": hi,
                     "r_hat": float(rh[v]), "ess_bulk": float(es[v])})
    return pd.DataFrame(rows).round(3).to_string(index=False)


def main():
    m = pd.read_csv("data/model_table_v2.csv")      # from Day 8 (has cross-price terms)
    m["PRODUCT_ID"] = m["PRODUCT_ID"].astype(str)

    # ---------- 1. Model A: common elasticity + SKU intercepts (Bayesian version of Day 6/8) ----------
    # Prior on every coefficient: Normal(0, 2). Weakly informative: on a log-log scale
    # an effect of +/-4 would already be extreme, so this lets the data speak.
    weak = bmb.Prior("Normal", mu=0, sigma=2)
    priors_a = {"ln_price": weak, "ln_price_x_promo": weak, "promo_flag": weak,
                "display_share": weak, "mailer_share": weak,
                "ln_sib_price": weak, "ln_comp_price": weak,
                "sigma": bmb.Prior("HalfNormal", sigma=1)}
    model_a = bmb.Model(f"ln_units ~ {common} + (1|PRODUCT_ID)", m, priors=priors_a)
    idata_a = model_a.fit(draws=1000, tune=1000, chains=4, target_accept=0.9, **FIT)

    convergence_report(idata_a, "Model A")
    print(coef_table(idata_a, COEFS + ["sigma"]))

    post = group_ds(idata_a)
    reg = post["ln_price"]
    prom = post["ln_price"] + post["ln_price_x_promo"]
    for name, d in [("regular elasticity", reg), ("promoted elasticity", prom)]:
        lo, hi = np.quantile(d.values, [0.025, 0.975])
        print(f"{name}: mean {float(d.mean()):.3f} | 95% credible interval [{lo:.3f}, {hi:.3f}]")
    print("P(regular elasticity < -1, i.e. demand is elastic):", round(float((reg < -1).mean()), 3))
    print("P(competitor cross-price > 0):", round(float((post["ln_comp_price"] > 0).mean()), 3))
    print("P(promoted elasticity less negative than regular):",
          round(float((post["ln_price_x_promo"] > 0).mean()), 3))

    try:
        try:
            az.plot_trace(idata_a, var_names=["ln_price", "ln_price_x_promo", "mailer_share", "sigma"])
        except Exception:
            az.plot_trace_dist(idata_a, var_names=["ln_price", "ln_price_x_promo", "mailer_share", "sigma"])
        plt.savefig("day9_trace.png", dpi=110, bbox_inches="tight")
        plt.close("all")
    except Exception as e:
        print("(trace plot skipped:", type(e).__name__, ")")

    # ---------- 2. Prior sensitivity: tight prior centred at -2 vs the weak one ----------
    tight = dict(priors_a)
    tight["ln_price"] = bmb.Prior("Normal", mu=-2, sigma=0.5)
    model_t = bmb.Model(f"ln_units ~ {common} + (1|PRODUCT_ID)", m, priors=tight)
    idata_t = model_t.fit(draws=500, tune=500, chains=4, target_accept=0.9, **FIT)
    for label, idt in [("weak prior N(0, 2)", idata_a), ("tight prior N(-2, 0.5)", idata_t)]:
        d = group_ds(idt)["ln_price"].values.ravel()
        lo, hi = np.quantile(d, [0.025, 0.975])
        print(f"ln_price with {label}: mean {d.mean():.3f} [{lo:.3f}, {hi:.3f}]")
    # If both give nearly the same posterior, the data (not the prior) is driving the result.

    # ---------- 3. Model B: hierarchical elasticity by SKU (partial pooling) ----------
    # Each SKU gets its own price slope, drawn from a shared distribution. Noisy SKUs are
    # pulled toward the group average, which tames extreme per-SKU OLS estimates.
    model_b = bmb.Model(f"ln_units ~ {common} + (1 + ln_price|PRODUCT_ID)", m, priors=priors_a)
    idata_b = model_b.fit(draws=1000, tune=1500, chains=4, target_accept=0.95, **FIT)
    convergence_report(idata_b, "Model B")

    pb = group_ds(idata_b)
    slope = pb["ln_price"] + pb["ln_price|PRODUCT_ID"]
    dim = [d for d in slope.dims if d not in ("chain", "draw")][0]
    q = slope.quantile([0.025, 0.975], dim=("chain", "draw"))
    bayes = pd.DataFrame({"PRODUCT_ID": slope[dim].values.astype(str),
                          "bayes_mean": slope.mean(dim=("chain", "draw")).values,
                          "bayes_lo": q.sel(quantile=0.025).values,
                          "bayes_hi": q.sel(quantile=0.975).values})
    try:
        ols = pd.read_csv("data/sku_elasticities.csv")[["PRODUCT_ID", "elasticity", "p"]]
        ols["PRODUCT_ID"] = ols["PRODUCT_ID"].astype(str)
        bayes = bayes.merge(ols, on="PRODUCT_ID", how="left").rename(columns={"elasticity": "ols_per_sku"})
    except FileNotFoundError:
        pass
    bayes = bayes.sort_values("bayes_mean")
    print(bayes.round(3).to_string(index=False))
    print("SKUs whose 95% interval is entirely below 0:", int((bayes.bayes_hi < 0).sum()), "of", len(bayes))
    sd_name = "ln_price|PRODUCT_ID_sigma"
    if sd_name in pb:
        print("spread of SKU slopes around the group mean (posterior mean sd):",
              round(float(pb[sd_name].mean()), 3))
    bayes.to_csv("data/bayes_sku_elasticities.csv", index=False)

    # ---------- Notes (fill in) ----------
    # Model A: regular elasticity ... [..], promoted ... [..] (frequentist: -2.52 / -2.19)
    # P(elastic) = ..., P(competitor cross-price > 0) = ...
    # Prior sensitivity: weak ... vs tight ...
    # Model B: extreme per-SKU OLS values (e.g. 947798 at +3.3) shrink to ...


if __name__ == "__main__":      # required on Windows: PyMC starts worker processes
    main()