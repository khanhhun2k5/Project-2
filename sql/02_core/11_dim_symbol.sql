-- DIM: mỗi mã một dòng. exchange = giá trị khác NULL đầu tiên của mã (theo thứ hạng nguồn,
-- rồi thứ tự dòng), không có thì 'HOSE' (đúng logic merge_long_sources).
CREATE OR REPLACE TABLE dim_symbol AS
SELECT
    symbol,
    coalesce(arg_min(exchange, (source_rank, row_id)) FILTER (WHERE exchange IS NOT NULL), 'HOSE') AS exchange
FROM stg_ohlcv_long
WHERE symbol IS NOT NULL AND time IS NOT NULL
GROUP BY symbol
ORDER BY symbol
