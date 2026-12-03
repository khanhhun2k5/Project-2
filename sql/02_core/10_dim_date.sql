-- DIM: lịch giao dịch = các ngày VN-Index sạch (như preprocessing.clean_index):
-- bỏ dòng thiếu time/close, trùng ngày giữ dòng đầu, rồi bỏ close <= 0.
-- cal_pos : vị trí phiên (0, 1, 2, ...) dùng để tính gap
-- week_end: thứ Sáu kết thúc tuần (khớp pandas resample 'W-FRI'; thứ Bảy/CN thuộc tuần sau)
-- month_end: ngày cuối tháng (khớp resample 'ME')
CREATE OR REPLACE TABLE dim_date AS
WITH vn AS (
    SELECT time, close
    FROM stg_vnindex
    WHERE time IS NOT NULL AND close IS NOT NULL
    QUALIFY row_number() OVER (PARTITION BY time ORDER BY row_id) = 1
)
SELECT
    time,
    (row_number() OVER (ORDER BY time) - 1)::INTEGER AS cal_pos,
    time + CAST((5 - isodow(time) + 7) % 7 AS INTEGER) AS week_end,
    last_day(time)                                    AS month_end
FROM vn
WHERE close > 0
ORDER BY time
