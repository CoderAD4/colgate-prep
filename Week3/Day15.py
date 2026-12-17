import os
from pathlib import Path

# Move to the project root (the folder that contains data/), wherever this script is saved.
for p in [Path(__file__).resolve().parent, *Path(__file__).resolve().parents]:
    if (p / "data").exists():
        os.chdir(p)
        break

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import differential_evolution, minimize, LinearConstraint

# Building blocks from Days 12 and 13 (same folder).
from Day12 import CHANNELS, MEAN_SPEND, TRUE, T, scale, hill, contributions
from Day13 import build_and_fit, group_ds, L, Y_SCALE, LIFT_WINDOW, LIFT_CHANNEL

CUR = np.array([MEAN_SPEND[c] for c in CHANNELS])      # current weekly spend by channel ($k)
BUDGET = CUR.sum()
LOW, HIGH = 0.7, 1.3                                   # each channel may move +/-30% (as in Meridian's demo)
POSTERIOR_FILE = "data/day13_posterior.npz"
rng = np.random.default_rng(11)


# ---------- 1. Posterior draws from the Day 13 calibrated model (fitted once, then cached) ----------
def get_posterior():
    if os.path.exists(POSTERIOR_FILE):
        z = np.load(POSTERIOR_FILE)
        return {k: z[k] for k in z.files}
    df = pd.read_csv("data/mmm_sim.csv")
    xs = scale(df)
    t = np.arange(T).astype(float)
    w = 2 * np.pi * t / 52
    ys = df["sales"].values / Y_SCALE
    r = np.random.default_rng(7)                       # same simulated experiment as Day 13
    true_window = contributions(TRUE, xs)[LIFT_CHANNEL][LIFT_WINDOW].sum()
    lift_obs = true_window * np.exp(r.normal(0, 0.10)) / Y_SCALE
    idata = build_and_fit(xs, ys, t, w, lift=(lift_obs, 0.15 * lift_obs))
    post = group_ds(idata)
    g = {v: post[v].values.reshape(-1, *post[v].shape[2:]) for v in ["lam", "k", "s", "beta"]}
    np.savez(POSTERIOR_FILE, **g)
    return g


# ---------- 2. The simulator: weekly sales contributed by a spend plan ----------
def weekly_sales(spend, lam, k, s, beta, scale_out=1.0, truncate=True):
    """Weekly incremental sales ($k) if each channel is held at `spend` ($k/week) for a long time.
    Steady-state adstock = spend_scaled * (1 - lam^L)/(1 - lam)  (L-week window, as in the Day 13 model).
    Parameters may be (3,) for one set or (draws, 3) for many; the result is (draws,) or a scalar."""
    x = np.asarray(spend, float) / CUR
    factor = (1 - lam ** L) / (1 - lam) if truncate else 1 / (1 - lam)
    return (beta * hill(x * factor, k, s)).sum(axis=-1) * scale_out


def optimise(objective, cur, low=LOW, high=HIGH, budget=None, method="de"):
    budget = cur.sum() if budget is None else budget
    bounds = list(zip(low * cur, high * cur))
    if method == "de":
        r = differential_evolution(lambda x: -objective(x), bounds, seed=1, tol=1e-9, maxiter=400,
                                   constraints=LinearConstraint(np.ones((1, 3)), budget, budget))
    else:
        r = minimize(lambda x: -objective(x), cur * budget / cur.sum(), method="SLSQP", bounds=bounds,
                     constraints=[{"type": "eq", "fun": lambda x: x.sum() - budget}])
    return r.x


def main():
    g = get_posterior()
    S = g["lam"].shape[0]
    idx = rng.choice(S, size=min(1000, S), replace=False)
    D = {k: v[idx] for k, v in g.items()}                         # posterior draws used below
    fit_sales = lambda x, D=D: weekly_sales(x, D["lam"], D["k"], D["s"], D["beta"], Y_SCALE)
    true_sales = lambda x: weekly_sales(x, *[np.array([TRUE[c][p] for c in CHANNELS])
                                             for p in ("lam", "k", "s", "beta")], truncate=False)

    # ---------- 3. Optimise EXPECTED sales over the posterior (a decision under uncertainty) ----------
    expected = lambda x: fit_sales(x).mean()
    x_de = optimise(expected, CUR, method="de")
    x_sq = optimise(expected, CUR, method="slsqp")
    print(f"Weekly budget ${BUDGET:.0f}k, each channel within {LOW:.0%} to {HIGH:.0%} of current\n")
    tab = pd.DataFrame({"current": CUR, "optimised (DE)": x_de, "optimised (SLSQP)": x_sq}, index=CHANNELS)
    tab["change vs current"] = (tab["optimised (DE)"] / tab["current"] - 1) * 100
    print(tab.round(2))
    print("DE and SLSQP agree within $", round(float(np.abs(x_de - x_sq).max()), 3), "k per channel;",
          "budget used:", round(float(x_de.sum()), 3))

    # ---------- 4. How good is the recommendation, with uncertainty? ----------
    cur_draws, opt_draws = fit_sales(CUR), fit_sales(x_de)
    uplift = (opt_draws / cur_draws - 1) * 100
    lo, hi = np.quantile(uplift, [0.05, 0.95])
    print(f"\nWeekly incremental sales, current plan:   {cur_draws.mean():.1f} $k")
    print(f"Weekly incremental sales, optimised plan: {opt_draws.mean():.1f} $k")
    print(f"Uplift: {uplift.mean():.2f}%  [90% interval {lo:.2f}%, {hi:.2f}%] | "
          f"P(optimised beats current) = {float((uplift > 0).mean()):.2f}")

    # ---------- 5. Because we know the truth, check the recommendation against it ----------
    x_true = optimise(true_sales, CUR, method="de")
    print("\nAgainst the TRUE response curves:")
    print(f"  current plan {true_sales(CUR):.1f} | our recommendation {true_sales(x_de):.1f} | "
          f"true optimum {true_sales(x_true):.1f} ($k per week)")
    print(f"  true uplift of our recommendation: {(true_sales(x_de) / true_sales(CUR) - 1) * 100:.2f}% "
          f"(best possible {(true_sales(x_true) / true_sales(CUR) - 1) * 100:.2f}%)")
    print("  true optimal allocation:", dict(zip(CHANNELS, np.round(x_true, 2))))

    # ---------- 6. How stable is the recommendation? Optimise separately for each posterior draw ----------
    pick = rng.choice(len(idx), size=150, replace=False)
    per_draw = np.array([optimise(lambda x, j=j: weekly_sales(x, D["lam"][j], D["k"][j], D["s"][j],
                                                              D["beta"][j], Y_SCALE), CUR, method="slsqp")
                         for j in pick])
    q = np.quantile(per_draw, [0.05, 0.5, 0.95], axis=0)
    print("\nOptimal weekly spend if each posterior draw were the truth ($k): median [5%, 95%]")
    for i, c in enumerate(CHANNELS):
        print(f"  {c:8s} {q[1, i]:5.2f}  [{q[0, i]:5.2f}, {q[2, i]:5.2f}]   (current {CUR[i]:.1f}, "
              f"allowed {LOW * CUR[i]:.1f} to {HIGH * CUR[i]:.1f})")
    at_bound = ((per_draw <= LOW * CUR + 1e-3) | (per_draw >= HIGH * CUR - 1e-3)).mean(axis=0)
    print("  share of draws where the channel sits at its +/-30% limit:",
          dict(zip(CHANNELS, np.round(at_bound, 2))))

    # ---------- 7. What-if simulator ----------
    scenarios = {
        "current plan": CUR,
        "TV +20%": CUR * np.array([1.2, 1, 1]),
        "Social -30%": CUR * np.array([1, 1, 0.7]),
        "all channels +10%": CUR * 1.1,
        "all channels -10%": CUR * 0.9,
        "optimised (same budget)": x_de,
    }
    rows = []
    for name, x in scenarios.items():
        d = fit_sales(x)
        rows.append({"scenario": name, "spend $k/wk": x.sum(), "sales $k/wk (mean)": d.mean(),
                     "90% low": np.quantile(d, 0.05), "90% high": np.quantile(d, 0.95),
                     "true sales": true_sales(x),
                     "sales per extra $ vs current": ((d.mean() - cur_draws.mean()) / (x.sum() - BUDGET)
                                                      if abs(x.sum() - BUDGET) > 1e-6 else np.nan)})
    print("\nWhat-if scenarios")
    print(pd.DataFrame(rows).round(2).to_string(index=False))

    # ---------- 8. Flexible budget: how much does an extra dollar add when allocated optimally? ----------
    mult = np.linspace(0.7, 1.5, 17)
    best = []
    for m in mult:
        x = optimise(expected, CUR * m, low=LOW, high=HIGH, budget=BUDGET * m, method="slsqp")
        best.append(expected(x))
    best = np.array(best)
    marginal = np.gradient(best, BUDGET * mult)
    print("\nFlexible budget (optimal allocation at each total budget)")
    print(pd.DataFrame({"budget multiple": mult, "weekly budget $k": BUDGET * mult,
                        "sales $k/wk": best, "extra sales per extra $": marginal}).round(2)
          .iloc[::2].to_string(index=False))
    print("Budget level where the last dollar returns about $1:",
          f"{BUDGET * np.interp(1.0, marginal[::-1], mult[::-1]):.1f} $k/week"
          if marginal.min() < 1 < marginal.max() else "not reached in the range tested")

    # ---------- plots ----------
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
    xpos = np.arange(3)
    ax[0].bar(xpos - 0.2, CUR, 0.4, label="current")
    ax[0].bar(xpos + 0.2, x_de, 0.4, label="optimised", yerr=[x_de - q[0], q[2] - x_de], capsize=4)
    ax[0].set_xticks(xpos, CHANNELS); ax[0].set(title="Weekly spend ($k); bars = 90% range of per-draw optima")
    ax[0].legend()
    ax[1].hist(uplift, bins=30); ax[1].axvline(0, color="red")
    ax[1].set(title="Uplift of optimised vs current plan (%)", xlabel="% weekly incremental sales")
    ax[2].plot(BUDGET * mult, marginal, marker="o"); ax[2].axhline(1, color="red", lw=0.7)
    ax[2].set(title="Extra sales per extra $ (optimal allocation)", xlabel="weekly budget ($k)")
    plt.tight_layout(); plt.savefig("day15_optimisation.png", dpi=110); plt.close()

    # ---------- Notes (fill in) ----------
    # Recommended shift and its uplift, with P(beats current). Did the recommendation hit the +/-30% limits?
    # How close was it to the true optimum (regret)? How stable across posterior draws?
    # Budget level where an extra dollar stops paying back.


if __name__ == "__main__":
    main()