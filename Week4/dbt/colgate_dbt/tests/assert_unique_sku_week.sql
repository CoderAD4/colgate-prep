-- A singular test passes when the query returns ZERO rows. Any row here is a duplicate SKU-week.
select product_id, week_no, count(*) as n
from {{ ref('weekly_sku_price') }}
group by product_id, week_no
having count(*) > 1
