-- One row per SKU-week with shelf price, base price and promo flag (the Day 3/5 logic, in SQL).
-- Base price = 80th percentile of ASP within +/-6 weeks, needing at least 5 observations in the window.
with joined as (
    select
        w.*,
        p.manufacturer,
        p.brand,
        (w.sales - w.retail_disc - w.coupon_match_disc) / w.units as shelf_price
    from {{ ref('stg_weekly_sku') }} w
    left join {{ ref('stg_products') }} p using (product_id)
),

windowed as (
    select
        *,
        quantile_cont(asp, 0.8) over win as base_price_raw,
        count(*) over win                as n_in_window
    from joined
    window win as (
        partition by product_id
        order by week_no
        range between 6 preceding and 6 following
    )
),

priced as (
    select
        *,
        case when n_in_window >= 5 then base_price_raw end as base_price
    from windowed
)

select
    product_id, week_no, manufacturer, brand,
    units, sales, asp, shelf_price, base_price,
    coalesce(greatest(0, 1 - asp / base_price), 0)                     as discount_pct,
    case when base_price is not null and 1 - asp / base_price >= 0.10 then 1 else 0 end as promo_flag
from priced
