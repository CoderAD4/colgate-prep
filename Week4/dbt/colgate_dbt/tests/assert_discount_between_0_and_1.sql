select product_id, week_no, discount_pct
from {{ ref('weekly_sku_price') }}
where discount_pct < 0 or discount_pct > 1
