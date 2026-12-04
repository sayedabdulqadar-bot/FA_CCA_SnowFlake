-- =====================================================================
-- Financial Analytics (BCB701) CCA  |  Sayed Abdul Qadar  |  USN 1BY23CB049  |  R = 49
-- Snowflake worksheet. Run ALL (not one line). Names are fully qualified.
-- Statements marked "-- @save name" are exported to CSV by fa_cca.py --snowflake.
-- Portfolio simulation (min-variance / max-Sharpe) and charts are done in Python.
-- =====================================================================

-- ---------- 0. SETUP ----------
CREATE WAREHOUSE IF NOT EXISTS fa_wh WAREHOUSE_SIZE='XSMALL' AUTO_SUSPEND=60 AUTO_RESUME=TRUE;
CREATE DATABASE IF NOT EXISTS fa_db;
CREATE SCHEMA IF NOT EXISTS fa_db.market;
USE WAREHOUSE fa_wh;
USE DATABASE fa_db;
USE SCHEMA market;

-- ---------- A. LOAD CHECK (raw table is ALL_PRICES_RAW, loaded from Python) ----------
-- @save A_row_counts
SELECT ticker, COUNT(*) AS rows_loaded, MIN(trade_date)::DATE AS first_date, MAX(trade_date)::DATE AS last_date
FROM fa_db.market.all_prices_raw GROUP BY ticker ORDER BY ticker;

-- ---------- B. CLEANING ----------
-- remove duplicates, align every instrument to the NIFTY (NSEI) trading calendar,
-- forward-fill missing PRICES (LAST_VALUE ... IGNORE NULLS)
CREATE OR REPLACE TABLE fa_db.market.all_prices AS
WITH dedup AS (
    SELECT ticker, trade_date::DATE AS trade_date, NULLIF(open,0) AS open, NULLIF(high,0) AS high,
           NULLIF(low,0) AS low, NULLIF(close,0) AS close, volume
    FROM fa_db.market.all_prices_raw
    QUALIFY ROW_NUMBER() OVER (PARTITION BY ticker, trade_date::DATE ORDER BY trade_date) = 1
),
cal  AS (SELECT trade_date FROM dedup WHERE ticker = 'NSEI' AND close IS NOT NULL),
tk   AS (SELECT DISTINCT ticker FROM dedup),
grid AS (SELECT t.ticker, c.trade_date FROM tk t CROSS JOIN cal c),
j    AS (SELECT g.ticker, g.trade_date, d.open, d.high, d.low, d.close, d.volume
         FROM grid g LEFT JOIN dedup d ON d.ticker = g.ticker AND d.trade_date = g.trade_date)
SELECT ticker, trade_date,
       LAST_VALUE(open)  IGNORE NULLS OVER (PARTITION BY ticker ORDER BY trade_date ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS open,
       LAST_VALUE(high)  IGNORE NULLS OVER (PARTITION BY ticker ORDER BY trade_date ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS high,
       LAST_VALUE(low)   IGNORE NULLS OVER (PARTITION BY ticker ORDER BY trade_date ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS low,
       LAST_VALUE(close) IGNORE NULLS OVER (PARTITION BY ticker ORDER BY trade_date ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS close,
       volume
FROM j;

-- before / after report (zero or missing closes are treated as missing)
-- @save B_cleaning_report
WITH raw AS (SELECT ticker, trade_date::DATE AS d, NULLIF(close,0) AS close FROM fa_db.market.all_prices_raw),
cal  AS (SELECT DISTINCT d FROM raw WHERE ticker = 'NSEI' AND close IS NOT NULL),
st   AS (SELECT ticker, COUNT(*) AS n_raw, COUNT(DISTINCT d) AS n_dates, COUNT_IF(close IS NULL) AS n_missing FROM raw GROUP BY ticker),
m    AS (SELECT r.ticker,
                COUNT(DISTINCT IFF(r.close IS NOT NULL AND cal.d IS NOT NULL, r.d, NULL)) AS n_matched,
                COUNT(DISTINCT IFF(r.close IS NOT NULL AND cal.d IS NULL,     r.d, NULL)) AS n_off_calendar
         FROM raw r LEFT JOIN cal ON r.d = cal.d GROUP BY r.ticker),
c    AS (SELECT ticker, COUNT(*) AS n_clean FROM fa_db.market.all_prices GROUP BY ticker)
SELECT st.ticker, st.n_raw AS rows_before, st.n_raw - st.n_dates AS duplicates_removed,
       st.n_missing AS missing_or_zero_close, m.n_off_calendar AS non_trading_days_dropped,
       c.n_clean AS rows_after, c.n_clean - m.n_matched AS gaps_filled
FROM st JOIN m USING (ticker) JOIN c USING (ticker) ORDER BY st.ticker;

-- daily log returns (LAG window function)
CREATE OR REPLACE VIEW fa_db.market.returns AS
SELECT ticker, trade_date, close,
       LN(close / NULLIF(LAG(close) OVER (PARTITION BY ticker ORDER BY trade_date), 0)) AS log_ret
FROM fa_db.market.all_prices;

-- ---------- C. DESCRIPTIVE STATISTICS ----------
-- Skewness / excess kurtosis written out with the sample-adjusted formulas (normal distribution => kurtosis 0)
-- @save C_descriptive_stats
WITH b AS (SELECT ticker, COUNT(log_ret) AS n, AVG(log_ret) AS m, STDDEV(log_ret) AS s, MEDIAN(log_ret) AS med
           FROM fa_db.market.returns WHERE log_ret IS NOT NULL AND ticker IN ('UPL', 'VEDL', 'BHARTIARTL', 'ONGC', 'BAJAJ-AUTO') GROUP BY ticker),
z AS (SELECT r.ticker,
             SUM(POWER((r.log_ret - b.m) / NULLIF(b.s, 0), 3)) AS s3,
             SUM(POWER((r.log_ret - b.m) / NULLIF(b.s, 0), 4)) AS s4
      FROM fa_db.market.returns r JOIN b ON r.ticker = b.ticker WHERE r.log_ret IS NOT NULL GROUP BY r.ticker)
SELECT b.ticker,
       ROUND(b.m * 100, 4)   AS mean_pct,
       ROUND(b.med * 100, 4) AS median_pct,
       ROUND(b.s * 100, 4)   AS volatility_pct,
       ROUND(b.n / NULLIF((b.n - 1) * (b.n - 2), 0) * z.s3, 4) AS skewness,
       ROUND(b.n * (b.n + 1) / NULLIF((b.n - 1) * (b.n - 2) * (b.n - 3), 0) * z.s4
             - 3 * POWER(b.n - 1, 2) / NULLIF((b.n - 2) * (b.n - 3), 0), 4) AS excess_kurtosis
FROM b JOIN z ON b.ticker = z.ticker
ORDER BY excess_kurtosis DESC;

-- ---------- D. CORRELATION (5x5 grid, stocks only) ----------
-- @save D_correlation_matrix
SELECT a.ticker AS stock_1, b.ticker AS stock_2, ROUND(CORR(a.log_ret, b.log_ret), 3) AS correlation
FROM fa_db.market.returns a
JOIN fa_db.market.returns b ON a.trade_date = b.trade_date
WHERE a.ticker IN ('UPL', 'VEDL', 'BHARTIARTL', 'ONGC', 'BAJAJ-AUTO') AND b.ticker IN ('UPL', 'VEDL', 'BHARTIARTL', 'ONGC', 'BAJAJ-AUTO')
GROUP BY a.ticker, b.ticker ORDER BY a.ticker, b.ticker;

-- base-100 series for the normalised price chart
CREATE OR REPLACE VIEW fa_db.market.v_norm100 AS
SELECT ticker, trade_date,
       100 * close / FIRST_VALUE(close) OVER (PARTITION BY ticker ORDER BY trade_date ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS idx100
FROM fa_db.market.all_prices WHERE ticker IN ('UPL', 'VEDL', 'BHARTIARTL', 'ONGC', 'BAJAJ-AUTO');

-- ---------- E. RISK ----------
-- Historical-simulation VaR on Rs 10,00,000, confidence 95%, horizon 6 days (sqrt-t rule)
-- All five stocks shown; use the row of your HIGHEST-WEIGHT stock.
-- @save E_var
SELECT ticker,
       ROUND(-PERCENTILE_CONT(0.05) WITHIN GROUP (ORDER BY log_ret) * 100, 3)                    AS hist_var_pct_1d,
       ROUND(-PERCENTILE_CONT(0.05) WITHIN GROUP (ORDER BY log_ret) * 1000000, 0)                AS hist_var_inr_1d,
       ROUND(-PERCENTILE_CONT(0.05) WITHIN GROUP (ORDER BY log_ret) * 1000000 * SQRT(6), 0)  AS hist_var_inr_6d,
       -- parametric (normal): z*sigma - mu ; z = 1.6449 for 95%
       ROUND((1.6449 * STDDEV(log_ret) - AVG(log_ret)) * 1000000, 0)   AS param_var_inr_1d,
       ROUND((1.6449 * STDDEV(log_ret) - AVG(log_ret)) * 1000000 * SQRT(6), 0) AS param_var_inr_6d
FROM fa_db.market.returns
WHERE log_ret IS NOT NULL AND ticker IN ('UPL', 'VEDL', 'BHARTIARTL', 'ONGC', 'BAJAJ-AUTO')
GROUP BY ticker;

-- ---------- F. PORTFOLIO INPUTS ----------
-- annualised mean return (252 trading days)
-- @save F_annualised_returns
SELECT ticker, ROUND(AVG(log_ret) * 252, 4) AS ann_return, ROUND(STDDEV(log_ret) * SQRT(252), 4) AS ann_vol
FROM fa_db.market.returns WHERE log_ret IS NOT NULL AND ticker IN ('UPL', 'VEDL', 'BHARTIARTL', 'ONGC', 'BAJAJ-AUTO') GROUP BY ticker;

-- annualised covariance matrix
-- @save F_covariance_matrix
SELECT a.ticker AS stock_1, b.ticker AS stock_2, ROUND(COVAR_SAMP(a.log_ret, b.log_ret) * 252, 6) AS ann_cov
FROM fa_db.market.returns a JOIN fa_db.market.returns b ON a.trade_date = b.trade_date
WHERE a.ticker IN ('UPL', 'VEDL', 'BHARTIARTL', 'ONGC', 'BAJAJ-AUTO') AND b.ticker IN ('UPL', 'VEDL', 'BHARTIARTL', 'ONGC', 'BAJAJ-AUTO')
GROUP BY a.ticker, b.ticker ORDER BY a.ticker, b.ticker;

-- beta vs NIFTY 50
-- @save F_beta
SELECT s.ticker, ROUND(REGR_SLOPE(s.log_ret, m.log_ret), 3) AS beta
FROM fa_db.market.returns s JOIN fa_db.market.returns m ON s.trade_date = m.trade_date AND m.ticker = 'NSEI'
WHERE s.ticker IN ('UPL', 'VEDL', 'BHARTIARTL', 'ONGC', 'BAJAJ-AUTO', 'ETH_USD') GROUP BY s.ticker ORDER BY beta DESC;

-- 30-day rolling volatility (first stock in basket; change the ticker for another)
-- @save F_rolling_vol_30d
SELECT trade_date,
       ROUND(STDDEV(log_ret) OVER (ORDER BY trade_date ROWS BETWEEN 29 PRECEDING AND CURRENT ROW) * 100, 4) AS roll_vol_30_pct
FROM fa_db.market.returns WHERE ticker = 'UPL' AND log_ret IS NOT NULL ORDER BY trade_date;

-- ---------- G. ADVANCED ----------
-- 3-sigma outlier days (anomaly flag)
-- @save G_anomaly_days
WITH st AS (SELECT ticker, AVG(log_ret) AS m, STDDEV(log_ret) AS s FROM fa_db.market.returns
            WHERE log_ret IS NOT NULL GROUP BY ticker)
SELECT r.ticker, r.trade_date, ROUND(r.log_ret * 100, 2) AS return_pct, ROUND((r.log_ret - x.m) / NULLIF(x.s, 0), 2) AS z_score
FROM fa_db.market.returns r JOIN st x ON r.ticker = x.ticker
WHERE r.ticker IN ('UPL', 'VEDL', 'BHARTIARTL', 'ONGC', 'BAJAJ-AUTO') AND ABS(r.log_ret - x.m) > 3 * x.s
ORDER BY r.ticker, r.trade_date;

-- count per stock
-- @save G_anomaly_counts
WITH st AS (SELECT ticker, AVG(log_ret) AS m, STDDEV(log_ret) AS s FROM fa_db.market.returns
            WHERE log_ret IS NOT NULL GROUP BY ticker)
SELECT r.ticker, COUNT(*) AS outlier_days
FROM fa_db.market.returns r JOIN st x ON r.ticker = x.ticker
WHERE r.ticker IN ('UPL', 'VEDL', 'BHARTIARTL', 'ONGC', 'BAJAJ-AUTO') AND ABS(r.log_ret - x.m) > 3 * x.s GROUP BY r.ticker ORDER BY outlier_days DESC;

-- crypto vs stocks: volatility and excess kurtosis
-- @save G_crypto_vs_stocks
WITH b AS (SELECT ticker, COUNT(log_ret) AS n, AVG(log_ret) AS m, STDDEV(log_ret) AS s
           FROM fa_db.market.returns WHERE log_ret IS NOT NULL AND ticker IN ('UPL', 'VEDL', 'BHARTIARTL', 'ONGC', 'BAJAJ-AUTO', 'ETH_USD') GROUP BY ticker),
z AS (SELECT r.ticker, SUM(POWER((r.log_ret - b.m) / NULLIF(b.s, 0), 4)) AS s4
      FROM fa_db.market.returns r JOIN b ON r.ticker = b.ticker WHERE r.log_ret IS NOT NULL GROUP BY r.ticker)
SELECT b.ticker, ROUND(b.s * 100, 4) AS volatility_pct,
       ROUND(b.n * (b.n + 1) / NULLIF((b.n - 1) * (b.n - 2) * (b.n - 3), 0) * z.s4
             - 3 * POWER(b.n - 1, 2) / NULLIF((b.n - 2) * (b.n - 3), 0), 3) AS excess_kurtosis
FROM b JOIN z ON b.ticker = z.ticker ORDER BY volatility_pct DESC;
