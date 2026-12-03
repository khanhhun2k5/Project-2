-- FACT: lợi suất ngày và cờ chất lượng (preprocessing.add_returns).
-- Biến: price_limit (biên độ), price_tick (sai số làm tròn giá), limit_slack (0.5 điểm % làm tròn bước giá),
--       hard_outlier (ngưỡng lỗi chắc chắn).
CREATE OR REPLACE TABLE fact_return_daily AS
WITH base AS (
    SELECT
        p.symbol, p.time, p.close,
        d.cal_pos,
        lag(p.close)  OVER w AS prev_close,
        lag(d.cal_pos) OVER w AS prev_pos
    FROM fact_price_daily AS p
    LEFT JOIN dim_date AS d ON d.time = p.time        -- phiên ngoài lịch VN-Index: cal_pos NULL
    WINDOW w AS (PARTITION BY p.symbol ORDER BY p.time)
),
ret AS (
    SELECT
        symbol, time,
        (cal_pos - prev_pos)::DOUBLE                  AS gap,     -- NULL nếu thiếu cal_pos / quan sát đầu
        close / prev_close - 1                        AS simple_ret,
        ln(close / prev_close)                        AS logret_raw,
        -- dung sai: biên độ + 0.5% + tick / giá đóng cửa trước
        getvariable('price_limit') + getvariable('limit_slack') + getvariable('price_tick') / prev_close AS tol
    FROM base
),
flags AS (
    SELECT
        *,
        coalesce(abs(simple_ret) > tol, FALSE)                          AS flag_beyond_limit,
        coalesce(abs(simple_ret) > getvariable('hard_outlier'), FALSE)  AS flag_hard_outlier,
        coalesce(gap > 1, FALSE)                                        AS flag_post_gap
    FROM ret
)
SELECT
    symbol, time, gap, simple_ret, logret_raw,
    flag_beyond_limit, flag_hard_outlier, flag_post_gap,
    -- logret sạch: chỉ khi hai phiên liên tiếp (gap = 1) và không vượt biên độ
    CASE WHEN logret_raw IS NOT NULL AND gap = 1 AND NOT flag_beyond_limit THEN logret_raw END AS logret
FROM flags
ORDER BY symbol, time
