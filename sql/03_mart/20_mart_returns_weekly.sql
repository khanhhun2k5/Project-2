-- MART: lợi suất log tuần = tổng lợi suất ngày trong tuần kết thúc thứ Sáu (W-FRI),
-- chỉ giữ tuần có ít nhất getvariable('min_days_week') ngày hợp lệ (như aggregate_returns).
CREATE OR REPLACE TABLE mart_returns_weekly AS
SELECT r.symbol, d.week_end AS time, sum(r.logret) AS logret, count(*) AS n_days
FROM mart_returns_daily AS r
JOIN dim_date AS d USING (time)
GROUP BY r.symbol, d.week_end
HAVING count(*) >= getvariable('min_days_week')
ORDER BY r.symbol, time;
