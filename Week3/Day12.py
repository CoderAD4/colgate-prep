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
from scipy.optimize import least_squares

rng = np.random.default_rng(42)

CHANNELS = ["TV", "Digital", "Social"]
MEAN_SPEND = {"TV": 20.0, "Digital": 12.0, "Social": 8.0}          # $k per week
TRUE = {"TV":      dict(lam=0.60, k=2.5, s=1.5, beta=60.0),
        "Digital": dict(lam=0.30, k=1.2, s=1.2, beta=35.0),
        "Social":  dict(lam=0.15, k=1.0, s=2.0, beta=12.0)}
CONTROLS_TRUE = dict(b0=150.0, trend=0.15, sin=12.0, cos=8.0)
T, T_TRAIN, NOISE_SD = 156, 130, 5.0


# ---------- 1. The two building blocks ----------
def adstock(x, lam):
    """Geometric adstock: a_t = x_t + lam * a_(t-1). Spend keeps working in later weeks."""
    out = np.empty_like(x, dtype=float)
    carry = 0.0
    for i, v in enumerate(x):
        carry = v + lam * carry
        out[i] = carry
    return out


def hill(a, k, s):
    """Saturation: a^s / (a^s + k^s). Goes 0 -> 1; k = adstocked level giving half the maximum effect."""
    return a ** s / (a ** s + k ** s)


# ---------- 2. Simulate data with KNOWN parameters ----------
def simulate():
    t = np.arange(T)
    w = 2 * np.pi * t / 52
    spend = {}
    for i, c in enumerate(CHANNELS):
        base = rng.gamma(4, 1 / 4, T)                                   # noisy, mean 1
        flight = np.repeat(rng.random(T // 4 + 1) < 0.65, 4)[:T]       # on/off flights of 4 weeks
        x = base * (0.25 + 1.2 * flight) * (1 + 0.3 * np.sin(w + 2 * i))
        spend[c] = x / x.mean() * MEAN_SPEND[c]
    df = pd.DataFrame({"week": t, **{f"spend_{c}": spend[c] for c in CHANNELS}})
    xs = scale(df)
    y = (CONTROLS_TRUE["b0"] + CONTROLS_TRUE["trend"] * t
         + CONTROLS_TRUE["sin"] * np.sin(w) + CONTROLS_TRUE["cos"] * np.cos(w))
    for c in CHANNELS:
        p = TRUE[c]
        y = y + p["beta"] * hill(adstock(xs[c], p["lam"]), p["k"], p["s"])
    df["sales"] = y + rng.normal(0, NOISE_SD, T)
    return df


def scale(df):
    """Channel spend divided by its own mean, so all channels live on a comparable scale."""
    return {c: df[f"spend_{c}"].values / MEAN_SPEND[c] for c in CHANNELS}


# ---------- 3. Model: sales = controls + sum_c beta_c * hill(adstock(spend_c)) ----------
def unpack(theta):
    ch = {c: dict(lam=theta[4 * i], k=theta[4 * i + 1], s=theta[4 * i + 2], beta=theta[4 * i + 3])
          for i, c in enumerate(CHANNELS)}
    ctl = dict(b0=theta[12], trend=theta[13], sin=theta[14], cos=theta[15])
    return ch, ctl


def contributions(ch, xs):
    return {c: ch[c]["beta"] * hill(adstock(xs[c], ch[c]["lam"]), ch[c]["k"], ch[c]["s"]) for c in CHANNELS}


def predict(theta, xs, t):
    ch, ctl = unpack(theta)
    w = 2 * np.pi * t / 52
    base = ctl["b0"] + ctl["trend"] * t + ctl["sin"] * np.sin(w) + ctl["cos"] * np.cos(w)
    return base + sum(contributions(ch, xs).values())


def fit(xs, y, t, n_train, n_starts=30):
    lo = np.array([0.0, 0.2, 0.5, 0.0] * 3 + [-1e3, -5, -200, -200])
    hi = np.array([0.9, 10., 4.0, 300.] * 3 + [1e3, 5, 200, 200])
    best = None
    for _ in range(n_starts):
        th0 = np.concatenate([[rng.uniform(0.1, 0.8), rng.uniform(0.5, 4), rng.uniform(0.8, 2.5),
                               rng.uniform(5, 60)] for _ in CHANNELS]
                             + [[y[:n_train].mean(), 0.0, 0.0, 0.0]])
        r = least_squares(lambda th: (predict(th, xs, t) - y)[:n_train], th0, bounds=(lo, hi))
        if best is None or r.cost < best.cost:
            best = r
    return best.x


# ---------- 4. ROI and marginal ROI ----------
def roi_table(ch, xs, df):
    rows = {}
    base = contributions(ch, xs)
    for c in CHANNELS:
        spend = df[f"spend_{c}"].sum()
        bumped = dict(xs); bumped[c] = xs[c] * 1.01                         # +1% spend in every week
        d_contrib = (ch[c]["beta"] * hill(adstock(bumped[c], ch[c]["lam"]), ch[c]["k"], ch[c]["s"])).sum() \
            - base[c].sum()
        rows[c] = dict(contribution=base[c].sum(), spend=spend,
                       ROI=base[c].sum() / spend, marginal_ROI=d_contrib / (0.01 * spend))
    return pd.DataFrame(rows).T


def steady_curve(p, mult):
    """Weekly contribution if the channel is held at `mult` x its normal weekly spend for a long time."""
    return p["beta"] * hill(mult / (1 - p["lam"]), p["k"], p["s"])


def main():
    df = simulate()
    xs = scale(df)
    t = np.arange(T)
    y = df["sales"].values
    df.to_csv("data/mmm_sim.csv", index=False)           # reused when we try PyMC-Marketing and Meridian

    theta = fit(xs, y, t, T_TRAIN)
    ch, ctl = unpack(theta)
    pred = predict(theta, xs, t)

    # ---------- fit quality ----------
    def r2(a, b): return 1 - ((a - b) ** 2).sum() / ((a - a.mean()) ** 2).sum()
    tr, te = slice(0, T_TRAIN), slice(T_TRAIN, T)
    print(f"R2 train: {r2(y[tr], pred[tr]):.3f} | R2 test: {r2(y[te], pred[te]):.3f} | "
          f"MAPE test: {np.mean(np.abs((y[te] - pred[te]) / y[te])) * 100:.1f}%")

    # ---------- parameter recovery ----------
    rows = []
    for c in CHANNELS:
        for name in ("lam", "k", "s", "beta"):
            rows.append({"channel": c, "param": name, "true": TRUE[c][name], "fitted": ch[c][name]})
    print("\nParameter recovery")
    print(pd.DataFrame(rows).round(2).to_string(index=False))
    print("\nAdstock half-life (weeks) true / fitted:",
          {c: (round(np.log(0.5) / np.log(TRUE[c]["lam"]), 1) if TRUE[c]["lam"] > 0 else 0,
               round(np.log(0.5) / np.log(ch[c]["lam"]), 1) if ch[c]["lam"] > 0 else 0) for c in CHANNELS})

    # ---------- ROI: truth vs fitted ----------
    true_roi = roi_table(TRUE, xs, df)
    fit_roi = roi_table(ch, xs, df)
    out = pd.concat({"true": true_roi[["ROI", "marginal_ROI"]], "fitted": fit_roi[["ROI", "marginal_ROI"]]}, axis=1)
    print("\nROI = contribution / spend ; marginal ROI = extra sales per extra $ at current spend")
    print(out.round(2))

    # ---------- plots ----------
    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    ax[0].plot(t, y, label="actual", lw=1)
    ax[0].plot(t, pred, label="fitted", lw=1)
    ax[0].axvline(T_TRAIN, color="k", ls="--"); ax[0].set(title="Sales: actual vs fitted (dashed = test start)")
    ax[0].legend()
    stack = [contributions(ch, xs)[c] for c in CHANNELS]
    ax[1].stackplot(t, *stack, labels=CHANNELS)
    ax[1].set(title="Fitted channel contributions ($k per week)"); ax[1].legend(loc="upper left")
    plt.tight_layout(); plt.savefig("day12_fit.png", dpi=110); plt.close()

    mult = np.linspace(0.01, 3, 120)
    fig, ax = plt.subplots(2, 3, figsize=(14, 7))
    for j, c in enumerate(CHANNELS):
        for lab, p, ls in (("true", TRUE[c], "-"), ("fitted", ch[c], "--")):
            resp = steady_curve(p, mult)
            ax[0, j].plot(mult * MEAN_SPEND[c], resp, ls, label=lab)
            ax[1, j].plot(mult[1:] * MEAN_SPEND[c], np.diff(resp) / np.diff(mult * MEAN_SPEND[c]), ls, label=lab)
        ax[0, j].axvline(MEAN_SPEND[c], color="grey", lw=0.8)
        ax[1, j].axvline(MEAN_SPEND[c], color="grey", lw=0.8)
        ax[1, j].axhline(1, color="red", lw=0.6)
        ax[0, j].set(title=f"{c}: response curve", xlabel="weekly spend ($k)", ylabel="weekly sales ($k)")
        ax[1, j].set(title=f"{c}: marginal ROI (red = 1)", xlabel="weekly spend ($k)")
    ax[0, 0].legend()
    plt.tight_layout(); plt.savefig("day12_response_curves.png", dpi=110); plt.close()

    # ---------- Notes (fill in) ----------
    # Which parameters are recovered well (lam? beta?) and which are not (k, s)?
    # Are ROI and marginal ROI recovered better than the individual parameters? Why?
    # Which channel is closest to saturation (lowest marginal ROI)?


if __name__ == "__main__":
    main()