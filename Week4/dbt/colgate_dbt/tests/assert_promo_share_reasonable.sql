-- Sanity band for the share of promo weeks (Day 5 found about 37%; a jump to 5% or 90% means the logic or data broke).
select promo_share
from (select avg(promo_flag) as promo_share from {{ ref('weekly_sku_price') }})
where promo_share not between 0.10 and 0.60
