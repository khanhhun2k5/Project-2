-- MART: phiên chạm trần/sàn (chỉ dùng cho notebook đánh giá biên độ giá).
-- Ngưỡng log-return: getvariable('near_limit_up') = ln(1 + 6.75%), getvariable('near_limit_down') = ln(1 - 6.75%).
CREATE OR REPLACE TABLE mart_price_limit_hits AS
SELECT
    symbol, time, logret,
    logret >= getvariable('near_limit_up')   AS hit_ceiling,
    logret <= getvariable('near_limit_down') AS hit_floor
FROM mart_returns_daily
ORDER BY symbol, time;
