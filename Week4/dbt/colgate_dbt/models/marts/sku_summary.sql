select
    product_id,
    any_value(manufacturer)                          as manufacturer,
    any_value(brand)                                 as brand,
    count(*)                                         as weeks_with_sales,
    sum(sales)                                       as total_sales,
    avg(units)                                       as avg_weekly_units,
    avg(asp)                                         as avg_asp,
    avg(promo_flag)                                  as promo_share,
    avg(case when promo_flag = 1 then discount_pct end) as avg_discount_when_promoted
from {{ ref('weekly_sku_price') }}
group by product_id
