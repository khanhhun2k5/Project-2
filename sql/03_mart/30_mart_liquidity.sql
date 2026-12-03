-- MART: giá trị giao dịch ngày (close x volume, nghìn đồng) theo mã — dùng chọn mã cho EASE.
CREATE OR REPLACE TABLE mart_liquidity AS
SELECT symbol, time, close * volume AS traded_value
FROM fact_price_daily
ORDER BY symbol, time;
