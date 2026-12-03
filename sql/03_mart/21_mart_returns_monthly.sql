-- MART: lợi suất log tháng (nhãn = ngày cuối tháng), giữ tháng có >= getvariable('min_days_month') ngày.
CREATE OR REPLACE TABLE mart_returns_monthly AS
SELECT r.symbol, last_day(r.time) AS time, sum(r.logret) AS logret, count(*) AS n_days
FROM mart_returns_daily AS r
GROUP BY r.symbol, last_day(r.time)
HAVING count(*) >= getvariable('min_days_month')
ORDER BY r.symbol, time;
