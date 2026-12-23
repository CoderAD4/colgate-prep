select
    cast(PRODUCT_ID as bigint) as product_id,
    MANUFACTURER               as manufacturer,
    BRAND                      as brand,
    COMMODITY_DESC             as commodity
from {{ source('raw', 'product') }}
