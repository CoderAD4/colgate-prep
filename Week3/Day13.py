import os
from pathlib import Path

# Move to the project root (the folder that contains data/), wherever this script is saved.
for p in [Path(__file__).resolve().parent, *Path(__file__).resolve().parents]:
    if (p / "data").exists():
        os.chdir(p)
        break

import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
import arviz as az

# Reuse the building blocks and the true parameters from Day 12 (same folder).
from Day12 import CHANNELS, MEAN_SPEND, TRUE, T, T_TRAIN, hill, scale, contributions, roi_table

L = 8                      # adstock window: carryover is truncated after 8 weeks
Y_SCALE = 100.0            # model sales in units of $100k so that priors are easy to read
LIFT_WINDOW = slice(40, 70)
LIFT_CHANNEL = "Social"    # the channel the data identified worst on Day 12


def group_ds(idata, group="posterior"):
    g = idata[group]
    return g.dataset if hasattr(g, "dataset") else g


def lag_matrix(x, n_lags):
    """Column j holds spend from j weeks earlier, so adstock = lag_matrix @ lam**[0..L-1]."""
    X = np.zeros((len(x), n_lags))
    for j in range(n_lags):
        X[j:, j] = x[:len(x) - j]
    return X


def build_and_fit(xs, ys, t, w, lift=None):
    """Bayesian MMM. `lift` = (observed incremental sales, its sd) from an experiment, or None."""
    Xlag = {c: lag_matrix(xs[c], L) for c in CHANNELS}
    tr = slice(0, T_TRAIN)
    with pm.Model():
        lam = pm.Beta("lam", 2, 2, shape=3)                          # carryover: any value in 0..1
        k = pm.Gamma("k", mu=1.5, sigma=1.0, shape=3)                # half-saturation (adstocked units)
        s = pm.Gamma("s", mu=1.5, sigma=0.7, shape=3)                # curve shape
        beta = pm.HalfNormal("beta", sigma=1.0, shape=3)             # max contribution, must be >= 0
        b0 = pm.Normal("b0", 1.5, 1.0)
        trend = pm.Normal("trend", 0, 0.01)
        b_sin = pm.Normal("b_sin", 0, 0.2)
        b_cos = pm.Normal("b_cos", 0, 0.2)
        sigma = pm.HalfNormal("sigma", 0.1)

        def channel(i, c, rows):
            weights = lam[i] ** pt.arange(L)
            ad = pt.dot(Xlag[c][rows], weights)
            return beta[i] * ad ** s[i] / (ad ** s[i] + k[i] ** s[i])

        mu = (b0 + trend * t[tr] + b_sin * np.sin(w[tr]) + b_cos * np.cos(w[tr])
              + sum(channel(i, c, tr) for i, c in enumerate(CHANNELS)))
        pm.Normal("y", mu=mu, sigma=sigma, observed=ys[tr])

        if lift is not None:          # calibration: the experiment measured this channel's contribution
            i = CHANNELS.index(LIFT_CHANNEL)
            pm.Normal("lift", mu=channel(i, LIFT_CHANNEL, LIFT_WINDOW).sum(),
                      sigma=lift[1], observed=lift[0])

        idata = pm.sample(draws=1000, tune=1500, chains=4, target_accept=0.95,
                          nuts_sampler="nutpie", random_seed=42, progressbar=False, cores=4)
    return idata


def report_convergence(idata, label):
    post = group_ds(idata)
    rhat = float(az.rhat(post).to_dataarray().max())
    ess = float(az.ess(post).to_dataarray().min())
    div = int(group_ds(idata, "sample_stats")["diverging"].sum())
    print(f"[{label}] max R-hat {rhat:.3f} | min ESS {ess:.0f} | divergences {div}")


def summarise(idata, xs, df, t, w, ys):
    """Posterior ROI, marginal ROI and test-set fit, all computed with numpy from the draws."""
    post = group_ds(idata)
    g = {v: post[v].values.reshape(-1, *post[v].shape[2:]) for v in
         ["lam", "k", "s", "beta", "b0", "trend", "b_sin", "b_cos"]}
    S = g["lam"].shape[0]
    Xlag = {c: lag_matrix(xs[c], L) for c in CHANNELS}
    out, total = {}, g["b0"][:, None] + g["trend"][:, None] * t[None, :] \
        + g["b_sin"][:, None] * np.sin(w)[None, :] + g["b_cos"][:, None] * np.cos(w)[None, :]
    for i, c in enumerate(CHANNELS):
        W = g["lam"][:, i][:, None] ** np.arange(L)[None, :]
        ad = W @ Xlag[c].T                                           # (draws, weeks)
        kk, ss, bb = g["k"][:, i][:, None], g["s"][:, i][:, None], g["beta"][:, i][:, None]
        contrib = bb * hill(ad, kk, ss)
        bumped = bb * hill(1.01 * ad, kk, ss)
        spend = df[f"spend_{c}"].sum()
        out[c] = dict(ROI=contrib.sum(axis=1) * Y_SCALE / spend,
                      mROI=(bumped.sum(axis=1) - contrib.sum(axis=1)) * Y_SCALE / (0.01 * spend))
        total = total + contrib
    pred = total.mean(axis=0) * Y_SCALE
    y = ys * Y_SCALE
    te = slice(T_TRAIN, T)
    r2 = 1 - ((y[te] - pred[te]) ** 2).sum() / ((y[te] - y[te].mean()) ** 2).sum()
    mape = np.mean(np.abs((y[te] - pred[te]) / y[te])) * 100
    return out, g, r2, mape


def fmt(x):
    lo, hi = np.quantile(x, [0.05, 0.95])
    return f"{np.mean(x):.2f} [{lo:.2f}, {hi:.2f}]"


def main():
    df = pd.read_csv("data/mmm_sim.csv")             # written by Day12.py
    xs = scale(df)
    t = np.arange(T).astype(float)
    w = 2 * np.pi * t / 52
    ys = df["sales"].values / Y_SCALE

    # The "experiment": the true Social contribution over weeks 40-69, measured with ~10% error.
    rng = np.random.default_rng(7)
    true_window = contributions(TRUE, xs)[LIFT_CHANNEL][LIFT_WINDOW].sum()
    lift_obs = true_window * np.exp(rng.normal(0, 0.10)) / Y_SCALE
    lift = (lift_obs, 0.15 * lift_obs)
    print(f"Experiment: {LIFT_CHANNEL} contributed {lift_obs * Y_SCALE:.1f} $k in weeks 40-69 "
          f"(+/- 15%); true value {true_window:.1f}")

    idata_a = build_and_fit(xs, ys, t, w)
    report_convergence(idata_a, "no calibration")
    idata_b = build_and_fit(xs, ys, t, w, lift=lift)
    report_convergence(idata_b, "calibrated")

    res_a, g_a, r2_a, mape_a = summarise(idata_a, xs, df, t, w, ys)
    res_b, g_b, r2_b, mape_b = summarise(idata_b, xs, df, t, w, ys)
    print(f"\nTest fit (last {T - T_TRAIN} weeks): no calibration R2 {r2_a:.3f}, MAPE {mape_a:.1f}% | "
          f"calibrated R2 {r2_b:.3f}, MAPE {mape_b:.1f}%")

    truth = roi_table(TRUE, xs, df)
    print("\nROI: posterior mean [90% interval]")
    print(f"{'channel':8s} {'true':>6s} {'no calibration':>22s} {'calibrated':>22s}")
    for c in CHANNELS:
        print(f"{c:8s} {truth.loc[c, 'ROI']:6.2f} {fmt(res_a[c]['ROI']):>22s} {fmt(res_b[c]['ROI']):>22s}")
    print("\nMarginal ROI: posterior mean [90% interval]")
    for c in CHANNELS:
        print(f"{c:8s} {truth.loc[c, 'marginal_ROI']:6.2f} {fmt(res_a[c]['mROI']):>22s} {fmt(res_b[c]['mROI']):>22s}")

    print("\nParameter posteriors (mean, sd): no calibration -> calibrated   [truth]")
    for i, c in enumerate(CHANNELS):
        for name, key in (("lam", "lam"), ("k", "k"), ("s", "s"), ("beta", "beta")):
            a, b = g_a[key][:, i], g_b[key][:, i]
            tv = TRUE[c][name] / (Y_SCALE if name == "beta" else 1)
            print(f"{c:8s} {name:5s} {a.mean():6.2f} ({a.std():.2f}) -> {b.mean():6.2f} ({b.std():.2f})   [{tv:.2f}]")

    # ---------- Notes (fill in) ----------
    # Which channel had the widest ROI interval without calibration? Did calibration narrow it?
    # Did calibration move the ROI of the OTHER channels? (It can, because contributions must add up.)
    # Parameter sd for k and s stay wide even when ROI is tight: the curve shape is still weakly identified.


if __name__ == "__main__":
    main()