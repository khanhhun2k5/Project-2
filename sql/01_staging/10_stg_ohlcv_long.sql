-- STAGING: đọc các file OHLCV dạng long (hose / extended / market) thành MỘT bảng.
-- Biến DuckDB do Python đặt (SET VARIABLE):
--   long_files   : danh sách đường dẫn (posix) tới các file long
--   long_sources : danh sách struct {name, file, rank} (tên logic, tên file, thứ hạng ưu tiên)
-- Đọc toàn bộ dạng VARCHAR rồi ép kiểu bằng try_cast (giá trị hỏng -> NULL, giống pandas errors="coerce").
-- DuckDB tự bỏ BOM utf-8-sig ở đầu file; file thiếu cột exchange -> NULL nhờ union_by_name.
CREATE OR REPLACE TABLE stg_ohlcv_long AS
WITH raw AS (
    -- row_id giữ thứ tự dòng trong file (preserve_insertion_order mặc định bật)
    SELECT row_number() OVER () AS row_id, *
    FROM read_csv(getvariable('long_files'), union_by_name = true, filename = true,
                  header = true, all_varchar = true)
),
src AS (
    SELECT unnest(getvariable('long_sources'), recursive := true)
)
SELECT
    r.row_id,
    trim(r.symbol)                  AS symbol,
    try_cast(r.time AS DATE)        AS time,
    try_cast(r.open AS DOUBLE)      AS open,
    try_cast(r.high AS DOUBLE)      AS high,
    try_cast(r.low AS DOUBLE)       AS low,
    try_cast(r.close AS DOUBLE)     AS close,
    try_cast(r.volume AS DOUBLE)    AS volume,
    trim(r.exchange)                AS exchange,
    s.name                          AS source,
    s.rank                          AS source_rank
FROM raw AS r
JOIN src AS s ON parse_filename(r.filename) = s.file
