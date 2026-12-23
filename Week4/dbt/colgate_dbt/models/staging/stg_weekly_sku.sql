-- Staging: rename, cast types, drop rows that cannot be used for price analysis.
select
    cast(PRODUCT_ID as bigint)   as product_id,
    cast(WEEK_NO as integer)     as week_no,
    cast(units as double)        as units,
    cast(sales as double)        as sales,
    cast(retail_disc as double)  as retail_disc,
    cast(coupon_match_disc as double) as coupon_match_disc,
    cast(asp as double)          as asp
from {{ source('raw', 'weekly_sku') }}
where units > 0
  and asp > 0
