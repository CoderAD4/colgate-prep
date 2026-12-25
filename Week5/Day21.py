import os
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Move to the project root (the folder that contains data/), wherever this script is saved.
for p in [HERE, *HERE.parents]:
    if (p / "data").exists():
        os.chdir(p)
        break
sys.path.insert(0, str(HERE))
for extra in (p for p in [Path.cwd() / "Week3"] if p.exists()):
    sys.path.insert(0, str(extra))                      # find Day12.py wherever it was saved

import numpy as np
import pandas as pd
from scipy.optimize import milp, LinearConstraint, Bounds

from Day12 import CHANNELS, MEAN_SPEND, hill            # the Hill curve and channel spend levels from Day 12

L, Y_SCALE = 8, 100.0                                    # same adstock window and sales scale as Day 13
CUR = np.array([MEAN_SPEND[c] for c in CHANNELS])        # current weekly spend by channel ($k)


# =====================================================================================
# PART A. Which channels to switch on, and how much to spend on each? (mixed-integer)
# =====================================================================================
# Decisions: y_c = 1 if the channel is active (binary), spend_c (continuous).
# Rules: an active channel spends between LOW x current and HIGH x current; each active channel has a fixed
# running cost; at most K channels; total (spend + fixed costs) within the budget.
# The response curves are S-shaped, but a MILP needs linear pieces, so each curve is replaced by a
# piecewise-linear concave envelope that the solver can follow segment by segment.

def load_posterior():
    z = np.load("data/day13_posterior.npz")             # cached by Day 15
    return {k: z[k] for k in z.files}


def make_response(P):
    def response(i, x):
        """Expected weekly incremental sales ($k) of channel i at weekly spend x, averaged over posterior draws."""
        lam, k, s, beta = (P[n][:, i] for n in ("lam", "k", "s", "beta"))
        factor = (1 - lam ** L) / (1 - lam)
        return float((beta * hill(x / CUR[i] * factor, k, s)).mean() * Y_SCALE)
    return response


def concave_envelope(xs, ys):
    """Upper hull of the points: the smallest concave curve lying on or above them."""
    hull = []
    for p in zip(xs, ys):
        while len(hull) >= 2:
            (x0, y0), (x1, y1) = hull[-2], hull[-1]
            if (x1 - x0) * (p[1] - y0) - (y1 - y0) * (p[0] - x0) >= 0:
                hull.pop()
            else:
                break
        hull.append(p)
    hx, hy = zip(*hull)
    return np.array(hx), np.array(hy)


def plan_channels(response, budget, max_active, fixed, low=0.5, high=2.0, grid=17):
    segs = []
    for i in range(len(CHANNELS)):
        xs = np.linspace(low * CUR[i], high * CUR[i], grid)
        hx, hy = concave_envelope(xs, [response(i, x) for x in xs])
        segs.append((hx, hy))
    n_seg = [len(hx) - 1 for hx, _ in segs]
    n = len(CHANNELS) + sum(n_seg)                      # variables: y_0..y_2, then the segment amounts
    pos, start = [], len(CHANNELS)
    for m in n_seg:
        pos.append(range(start, start + m)); start += m

    cost = np.zeros(n)                                  # minimise minus the response
    lb, ub = np.zeros(n), np.ones(n)
    integrality = np.zeros(n)
    A_budget, A_count = np.zeros(n), np.zeros(n)
    A_link = np.zeros((len(CHANNELS), n))
    for i, (hx, hy) in enumerate(segs):
        integrality[i] = 1
        cost[i] = -hy[0]                                # response at the minimum spend, if active
        A_budget[i] = hx[0] + fixed[i]                  # minimum spend plus fixed cost
        A_count[i] = 1
        A_link[i, i] = -(hx[-1] - hx[0])                # segments can only be used if the channel is active
        for j, v in enumerate(pos[i]):
            width = hx[j + 1] - hx[j]
            ub[v] = width
            cost[v] = -(hy[j + 1] - hy[j]) / width      # slope of the segment
            A_budget[v] = 1
            A_link[i, v] = 1
    cons = [LinearConstraint(A_budget, -np.inf, budget),
            LinearConstraint(A_count, -np.inf, max_active),
            LinearConstraint(A_link, -np.inf, 0)]
    r = milp(cost, constraints=cons, integrality=integrality, bounds=Bounds(lb, ub))
    if not r.success:
        return None
    x = r.x
    spend = np.array([segs[i][0][0] * round(x[i]) + sum(x[v] for v in pos[i]) if round(x[i]) else 0.0
                      for i in range(len(CHANNELS))])
    active = [bool(round(x[i])) for i in range(len(CHANNELS))]
    return active, spend, -r.fun


def part_a():
    P = load_posterior()
    response = make_response(P)
    fixed = np.array([1.5, 1.0, 0.5])                   # ASSUMPTION: weekly fixed cost of running each channel ($k)
    print("PART A: channel activation and spend (MILP)")
    print(f"fixed weekly costs ($k): {dict(zip(CHANNELS, fixed))}; an active channel spends 0.5x to 2x its current level\n")
    rows = []
    for budget, K in [(12, 3), (20, 3), (28, 3), (40, 3), (55, 3), (40, 2)]:
        out = plan_channels(response, budget, K, fixed)
        if out is None:
            rows.append({"budget": budget, "max channels": K, "result": "infeasible"})
            continue
        active, spend, pw = out
        exact = sum(response(i, spend[i]) for i in range(len(CHANNELS)) if active[i])
        rows.append({"budget": budget, "max channels": K,
                     "active": "+".join(c for c, a in zip(CHANNELS, active) if a) or "none",
                     **{f"{c} spend": round(float(spend[i]), 1) for i, c in enumerate(CHANNELS)},
                     "fixed costs": round(float(sum(fixed[i] for i in range(3) if active[i])), 1),
                     "sales (MILP)": round(pw, 1), "sales (exact curve)": round(exact, 1)})
    print(pd.DataFrame(rows).fillna("").to_string(index=False))
    print("\n'MILP' sales use the piecewise-linear envelope; 'exact' re-evaluates the chosen spend on the true fitted curves."
          "\nThe envelope can sit above the true curve (where it is S-shaped) or below it (between grid points, where it is"
          "\nconcave), so either column can be higher. A small gap means the linear approximation was good enough.")


# =====================================================================================
# PART B. A 13-week promotion calendar for one product (all-binary MILP)
# =====================================================================================
# Decision: for each week, no promotion or one of a few discount depths.
# Rules: at most N promotions, no promotions in consecutive weeks, discount cost within a trade-spend cap.

def promo_calendar():
    path = Path("Week4/api/model/elasticity_results.json")
    e_prom = json.loads(path.read_text())["promoted_elasticity"]["estimate"] if path.exists() else -2.19
    weeks, depths = 13, (0.10, 0.20, 0.30)
    price, cogs, base_q = 1.0, 0.45, 1000.0             # ASSUMPTIONS: unit price, unit cost, average weekly units
    max_promos, trade_cap = 4, 600.0                    # at most 4 promotions; discount cost cap (price units)
    t = np.arange(weeks)
    q = base_q * (1 + 0.25 * np.sin(2 * np.pi * t / weeks + 1.0))          # stylised seasonal baseline demand
    event = np.ones(weeks); event[[4, 10]] = 1.5                           # two holiday weeks: promotions respond 50% more
    cost = cogs * price
    profit_base = q * (price - cost)

    options = [(w, k) for w in range(weeks) for k in range(len(depths))]
    gain, trade = [], []
    for w, k in options:
        d = depths[k]
        units = q[w] * (1 - d) ** e_prom * event[w]
        gain.append(units * (price * (1 - d) - cost) - profit_base[w])     # extra profit vs not promoting
        trade.append(units * d * price)                                    # money given away as discount
    gain, trade = np.array(gain), np.array(trade)
    nv = len(options)

    rows, ub_rows = [], []
    for w in range(weeks):                              # at most one depth per week
        a = np.zeros(nv); a[[i for i, (ww, _) in enumerate(options) if ww == w]] = 1
        rows.append(a); ub_rows.append(1)
    for w in range(weeks - 1):                          # no promotion in two consecutive weeks
        a = np.zeros(nv); a[[i for i, (ww, _) in enumerate(options) if ww in (w, w + 1)]] = 1
        rows.append(a); ub_rows.append(1)
    rows.append(np.ones(nv)); ub_rows.append(max_promos)
    rows.append(trade); ub_rows.append(trade_cap)
    r = milp(-gain, constraints=LinearConstraint(np.array(rows), -np.inf, np.array(ub_rows)),
             integrality=np.ones(nv), bounds=Bounds(0, 1))

    pick = [options[i] for i in range(nv) if r.x[i] > 0.5]
    print("\nPART B: 13-week promotion calendar (MILP)")
    print(f"promoted elasticity used: {e_prom:.2f} | unit cost {cogs:.0%} of price | at most {max_promos} promotions, "
          f"never back to back, discount cost <= {trade_cap:.0f}")
    print("per-promotion gain by depth (best week):",
          {f"{int(d * 100)}%": round(float(max(g for (w, k), g in zip(options, gain) if k == kk)), 1)
           for kk, d in enumerate(depths)})
    cal = ["-"] * weeks
    for w, k in pick:
        cal[w] = f"{int(depths[k] * 100)}%"
    print("calendar (week: depth):", {w + 1: c for w, c in enumerate(cal) if c != "-"})
    print(f"extra profit vs no promotions: {-r.fun:,.1f} | discount cost used: "
          f"{sum(trade[i] for i in range(nv) if r.x[i] > 0.5):,.0f} of {trade_cap:.0f}")

    # What the rules cost: pick the best single options with no adjacency rule or cap
    best_per_week = np.array([max(gain[i] for i, (ww, _) in enumerate(options) if ww == w) for w in range(weeks)])
    naive = np.sort(best_per_week)[::-1][:max_promos].sum()
    print(f"same 4 best weeks ignoring the no-back-to-back rule and the cap: {naive:,.1f} "
          f"(rules cost {max(naive + r.fun, 0):,.1f})")
    print("NOTE: demand, price and cost are stylised assumptions; Day 11 found no pull-forward, so none is modelled.")


if __name__ == "__main__":
    part_a()
    promo_calendar()
