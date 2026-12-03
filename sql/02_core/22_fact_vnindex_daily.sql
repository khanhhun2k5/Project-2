-- FACT: VN-Index sạch và lợi suất log (preprocessing.clean_index).
-- Thứ tự như pandas: bỏ thiếu time/close, trùng ngày giữ dòng đầu, SAU ĐÓ mới bỏ close <= 0.
CREATE OR REPLACE TABLE fact_vnindex_daily AS
WITH vn AS (
    SELECT *
    FROM stg_vnindex
    WHERE time IS NOT NULL AND close IS NOT NULL
    QUALIFY row_number() OVER (PARTITION BY time ORDER BY row_id) = 1
),
pos AS (
    SELECT * FROM vn WHERE close > 0
)
SELECT
    time, open, high, low, close, volume,
    ln(close) - lag(ln(close)) OVER (ORDER BY time) AS logret,
    coalesce(volume = 0, FALSE)                     AS flag_no_trade
FROM pos
ORDER BY time
