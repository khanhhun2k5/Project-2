-- MART: lợi suất log ngày sạch dạng long (symbol, time, logret) — đầu vào của mọi phân tích.
CREATE OR REPLACE TABLE mart_returns_daily AS
SELECT symbol, time, logret
FROM fact_return_daily
WHERE logret IS NOT NULL
ORDER BY symbol, time;
