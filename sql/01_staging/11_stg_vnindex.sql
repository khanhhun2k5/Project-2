-- STAGING: đọc file VN-Index (biến vnindex_file do Python đặt), ép kiểu bằng try_cast.
CREATE OR REPLACE TABLE stg_vnindex AS
WITH raw AS (
    SELECT row_number() OVER () AS row_id, *
    FROM read_csv(getvariable('vnindex_file'), header = true, all_varchar = true)
)
SELECT
    row_id,
    try_cast(time AS DATE)       AS time,
    try_cast(open AS DOUBLE)     AS open,
    try_cast(high AS DOUBLE)     AS high,
    try_cast(low AS DOUBLE)      AS low,
    try_cast(close AS DOUBLE)    AS close,
    try_cast(volume AS DOUBLE)   AS volume
FROM raw
