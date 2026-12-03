-- FACT: giá ngày sạch (merge_long_sources + clean_prices).
-- Biến: không cần.
CREATE OR REPLACE TABLE fact_price_daily AS
WITH dedup AS (
    -- bỏ dòng thiếu symbol/time; trùng (symbol, time) giữ nguồn có source_rank nhỏ nhất
    SELECT *
    FROM stg_ohlcv_long
    WHERE symbol IS NOT NULL AND time IS NOT NULL
    QUALIFY row_number() OVER (PARTITION BY symbol, time ORDER BY source_rank, row_id) = 1
),
px AS (
    -- giá <= 0 (lỗi nguồn) -> NULL; bỏ phiên không có close; open thiếu = close
    SELECT
        symbol, time, exchange, source, volume,
        CASE WHEN high  > 0 THEN high  END AS high,
        CASE WHEN low   > 0 THEN low   END AS low,
        CASE WHEN close > 0 THEN close END AS close,
        coalesce(CASE WHEN open > 0 THEN open END, CASE WHEN close > 0 THEN close END) AS open
    FROM dedup
),
rng AS (
    -- greatest/least bỏ qua NULL (giống max/min axis=1 của pandas)
    SELECT *, greatest(open, high, low, close) AS hi, least(open, high, low, close) AS lo
    FROM px
    WHERE close IS NOT NULL
)
SELECT
    r.symbol,
    r.time,
    r.open,
    r.hi                                              AS high,
    r.lo                                              AS low,
    r.close,
    -- volume cắt dưới 0; NULL giữ NULL (greatest sẽ bỏ qua NULL nên dùng CASE)
    CASE WHEN r.volume < 0 THEN 0 ELSE r.volume END   AS volume,
    coalesce(r.exchange, d.exchange)                  AS exchange,
    r.source,
    (r.high IS NULL OR r.low IS NULL OR r.high < r.hi - 1e-9 OR r.low > r.lo + 1e-9) AS flag_ohlc_repaired,
    -- sau khi cắt dưới 0, volume = 0 <=> volume gốc <= 0
    coalesce(r.volume <= 0, FALSE)                    AS flag_no_trade
FROM rng AS r
JOIN dim_symbol AS d USING (symbol)
ORDER BY r.symbol, r.time
