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

season = "sin1 + cos1 + sin2 + cos2 + trend"
common = ("ln_price + ln_price_x_promo + promo_flag + display_share + mailer_share"
          f" + ln_sib_price + ln_comp_price + {season}")
COEFS = ["ln_price", "ln_price_x_promo", "promo_flag", "display_share", "mailer_share"]

COGS_RATIO = 0.65     # ASSUMPTION: unit cost = 65% of base price. Change it and rerun to test sensitivity.


def group_ds(idata, group="posterior"):
    g = idata[group]
    return g.dataset if hasattr(g, "dataset") else g


def ci(x):
    lo, hi = np.quantile(x, [0.025, 0.975])
    return f"{np.mean(x):,.1f}  [{lo:,.1f}, {hi:,.1f}]"


def main():
    m = pd.read_csv("data/model_table_v2.csv")
    m["PRODUCT_ID"] = m["PRODUCT_ID"].astype(str)

    # ---------- 1. Refit Model A (Day 9) to get posterior draws ----------
    weak = bmb.Prior("Normal", mu=0, sigma=2)
    priors = {v: weak for v in COEFS + ["ln_sib_price", "ln_comp_price"]}
    priors["sigma"] = bmb.Prior("HalfNormal", sigma=1)
    model = bmb.Model(f"ln_units ~ {common} + (1|PRODUCT_ID)", m, priors=priors)
    idata = model.fit(inference_method="nutpie", draws=1000, tune=1000, chains=4,
                      target_accept=0.9, random_seed=42)
    post = group_ds(idata)
    b = {v: post[v].values.reshape(-1) for v in COEFS}          # each: (n_draws,)
    n_draws = len(b["ln_price"])
    print("posterior draws:", n_draws)

    # ---------- 2. Promo events and their counterfactual ("what if no promo?") ----------
    promo = m[m.promo_flag == 1].copy().reset_index(drop=True)
    typ = m[m.promo_flag == 0].groupby("PRODUCT_ID")[["display_share", "mailer_share"]].mean()
    d_typ = promo.PRODUCT_ID.map(typ.display_share).fillna(0).values
    m_typ = promo.PRODUCT_ID.map(typ.mailer_share).fillna(0).values

    # Counterfactual: price at base, promo_flag = 0, display/mailer at the SKU's normal non-promo level.
    # Difference in predicted ln(units), promo week minus counterfactual, for each draw (rows) and event (cols):
    dln = (promo.ln_price - np.log(promo.base_price)).values
    delta = (b["ln_price"][:, None] * dln[None, :]
             + b["ln_price_x_promo"][:, None] * promo.ln_price.values[None, :]
             + b["promo_flag"][:, None]
             + b["display_share"][:, None] * (promo.display_share.values - d_typ)[None, :]
             + b["mailer_share"][:, None] * (promo.mailer_share.values - m_typ)[None, :])
    ratio = np.exp(delta)                                        # promo volume / baseline volume

    units = promo.units.values[None, :]
    base_units = units / ratio                                   # baseline = actual / ratio (no retransformation bias)
    incr_units = units - base_units

    # ---------- 3. Uplift with uncertainty ----------
    print(f"\nPromo events: {len(promo)}")
    print("median uplift per event, posterior mean [95% interval] (%):",
          ci(np.median(ratio - 1, axis=1) * 100))
    print("total incremental units:", ci(incr_units.sum(axis=1)))
    print("incremental units as % of baseline units:", ci(incr_units.sum(axis=1) / base_units.sum(axis=1) * 100))

    # ---------- 4. Profitability (ASSUMPTION-DRIVEN: see COGS_RATIO) ----------
    cost = COGS_RATIO * promo.base_price.values[None, :]
    profit_promo = units * (promo.asp.values[None, :] - cost)
    profit_base = base_units * (promo.base_price.values[None, :] - cost)
    incr_profit = profit_promo - profit_base                     # (draws, events)

    total = incr_profit.sum(axis=1)
    print(f"\nCOGS assumed at {COGS_RATIO:.0%} of base price")
    print("total incremental profit ($):", ci(total))
    print("P(promotions were profitable overall):", round(float((total > 0).mean()), 3))
    ev_mean = incr_profit.mean(axis=0)
    print("share of promo events with negative expected profit:", round(float((ev_mean < 0).mean()), 3))

    # ---------- 5. By SKU ----------
    rows = []
    for pid in promo.PRODUCT_ID.unique():
        mask = (promo.PRODUCT_ID == pid).values
        t = incr_profit[:, mask].sum(axis=1)
        rows.append({"PRODUCT_ID": pid, "promo_weeks": int(mask.sum()),
                     "avg_discount_pct": round(promo.discount_pct[mask].mean() * 100, 1),
                     "median_uplift_pct": round(float(np.median(ratio[:, mask] - 1)) * 100, 0),
                     "incr_profit_mean": round(t.mean(), 0),
                     "P_profitable": round(float((t > 0).mean()), 2)})
    sku = pd.DataFrame(rows).sort_values("incr_profit_mean", ascending=False)
    print("\nBy SKU:")
    print(sku.to_string(index=False))
    sku.to_csv("data/promo_profit_by_sku.csv", index=False)

    # ---------- 6. By discount depth ----------
    bins = pd.cut(promo.discount_pct * 100, [10, 20, 30, 100], labels=["10-20%", "20-30%", "30%+"], right=False)
    rows = []
    for lab in bins.cat.categories:
        mask = (bins == lab).values
        if mask.sum() == 0:
            continue
        per_event = incr_profit[:, mask].mean(axis=1)
        rows.append({"discount_depth": lab, "events": int(mask.sum()),
                     "median_uplift_pct": round(float(np.median(ratio[:, mask] - 1)) * 100, 0),
                     "avg_incr_profit_per_event": round(per_event.mean(), 2),
                     "P_profitable": round(float((per_event > 0).mean()), 2)})
    print("\nBy discount depth:")
    print(pd.DataFrame(rows).to_string(index=False))

    # ---------- 7. Cost-ratio sensitivity and break-even ----------
    print("\nCOGS sensitivity")
    for c in [0.40, 0.50, 0.60, 0.65, 0.70, 0.80]:
        cost_c = c * promo.base_price.values[None, :]
        tot = (units * (promo.asp.values[None, :] - cost_c)
            - base_units * (promo.base_price.values[None, :] - cost_c)).sum(axis=1)
        print(f"COGS {c:.0%}: total incr. profit {ci(tot)} | P(profitable) {float((tot > 0).mean()):.2f}")

    # Profit is linear in c, so the break-even cost ratio has a closed form per draw:
    A = (units * promo.asp.values[None, :] - base_units * promo.base_price.values[None, :]).sum(axis=1)
    B = (promo.base_price.values[None, :] * (units - base_units)).sum(axis=1)
    be = A / B
    print("break-even COGS ratio (promotions profitable below this):", ci(be * 100), "%")
    # ---------- Notes (fill in) ----------
    # Median uplift ... [..] (empirical from Day 8: 150%)
    # Overall promo profitability under 65% COGS: ...; breakeven COGS ratio: ...
    # Deeper discounts: profit per event goes ... ; best SKUs ...; worst SKUs ...
    # Not captured: pull-forward (post-promo dip), cannibalization across SKUs, trade-spend costs.


if __name__ == "__main__":
    main()