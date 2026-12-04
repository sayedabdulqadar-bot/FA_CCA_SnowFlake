import os, sys, math, argparse, textwrap
import warnings, logging
warnings.filterwarnings("ignore")
logging.getLogger("snowflake").setLevel(logging.CRITICAL)
import numpy as np
import pandas as pd


NAME = "Sayed Abdul Qadar"
USN  = "1BY23CB049"
R    = 49            
SNOWFLAKE = True     
DEMO = False         
# ----------------------------------------------------------------------------

START, END = "2022-11-01", "2025-10-31"      # fixed for everyone (END is exclusive in yfinance)
TRADING_DAYS = 252
N_PORTFOLIOS = 200_000
SEED = 42

MASTER = ["RELIANCE","TCS","HDFCBANK","INFY","ICICIBANK","HINDUNILVR","ITC","SBIN","BHARTIARTL","KOTAKBANK",
 "LT","AXISBANK","BAJFINANCE","ASIANPAINT","MARUTI","HCLTECH","SUNPHARMA","TITAN","ULTRACEMCO","WIPRO",
 "NESTLEIND","ONGC","NTPC","POWERGRID","M&M","TATAMOTORS","TATASTEEL","JSWSTEEL","ADANIENT","ADANIPORTS",
 "COALINDIA","GRASIM","HINDALCO","BAJAJFINSV","BAJAJ-AUTO","BRITANNIA","CIPLA","DRREDDY","DIVISLAB","EICHERMOT",
 "HEROMOTOCO","INDUSINDBK","TECHM","APOLLOHOSP","BPCL","HDFCLIFE","SBILIFE","TATACONSUM","LTIM","UPL",
 "DMART","PIDILITIND","GODREJCP","DABUR","HAVELLS","SIEMENS","BOSCHLTD","AMBUJACEM","BANKBARODA","PNB",
 "GAIL","IOC","VEDL","ZOMATO","DLF","ICICIPRULI","MARICO"]
assert len(MASTER) == 67
CRYPTOS = ["BTC-USD", "ETH-USD", "SOL-USD", "XRP-USD"]


SQL_TEMPLATE = r"""-- =====================================================================
-- Financial Analytics (BCB701) CCA  |  {{NAME}}  |  USN {{USN}}  |  R = {{R}}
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
           FROM fa_db.market.returns WHERE log_ret IS NOT NULL AND ticker IN ({{STOCKS}}) GROUP BY ticker),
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
WHERE a.ticker IN ({{STOCKS}}) AND b.ticker IN ({{STOCKS}})
GROUP BY a.ticker, b.ticker ORDER BY a.ticker, b.ticker;

-- base-100 series for the normalised price chart
CREATE OR REPLACE VIEW fa_db.market.v_norm100 AS
SELECT ticker, trade_date,
       100 * close / FIRST_VALUE(close) OVER (PARTITION BY ticker ORDER BY trade_date ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS idx100
FROM fa_db.market.all_prices WHERE ticker IN ({{STOCKS}});

-- ---------- E. RISK ----------
-- Historical-simulation VaR on Rs 10,00,000, confidence {{CONF}}, horizon {{H}} days (sqrt-t rule)
-- All five stocks shown; use the row of your HIGHEST-WEIGHT stock.
-- @save E_var
SELECT ticker,
       ROUND(-PERCENTILE_CONT({{Q}}) WITHIN GROUP (ORDER BY log_ret) * 100, 3)                    AS hist_var_pct_1d,
       ROUND(-PERCENTILE_CONT({{Q}}) WITHIN GROUP (ORDER BY log_ret) * 1000000, 0)                AS hist_var_inr_1d,
       ROUND(-PERCENTILE_CONT({{Q}}) WITHIN GROUP (ORDER BY log_ret) * 1000000 * SQRT({{H}}), 0)  AS hist_var_inr_{{H}}d,
       -- parametric (normal): z*sigma - mu ; z = {{Z}} for {{CONF}}
       ROUND(({{Z}} * STDDEV(log_ret) - AVG(log_ret)) * 1000000, 0)   AS param_var_inr_1d,
       ROUND(({{Z}} * STDDEV(log_ret) - AVG(log_ret)) * 1000000 * SQRT({{H}}), 0) AS param_var_inr_{{H}}d
FROM fa_db.market.returns
WHERE log_ret IS NOT NULL AND ticker IN ({{STOCKS}})
GROUP BY ticker;

-- ---------- F. PORTFOLIO INPUTS ----------
-- annualised mean return (252 trading days)
-- @save F_annualised_returns
SELECT ticker, ROUND(AVG(log_ret) * 252, 4) AS ann_return, ROUND(STDDEV(log_ret) * SQRT(252), 4) AS ann_vol
FROM fa_db.market.returns WHERE log_ret IS NOT NULL AND ticker IN ({{STOCKS}}) GROUP BY ticker;

-- annualised covariance matrix
-- @save F_covariance_matrix
SELECT a.ticker AS stock_1, b.ticker AS stock_2, ROUND(COVAR_SAMP(a.log_ret, b.log_ret) * 252, 6) AS ann_cov
FROM fa_db.market.returns a JOIN fa_db.market.returns b ON a.trade_date = b.trade_date
WHERE a.ticker IN ({{STOCKS}}) AND b.ticker IN ({{STOCKS}})
GROUP BY a.ticker, b.ticker ORDER BY a.ticker, b.ticker;

-- beta vs NIFTY 50
-- @save F_beta
SELECT s.ticker, ROUND(REGR_SLOPE(s.log_ret, m.log_ret), 3) AS beta
FROM fa_db.market.returns s JOIN fa_db.market.returns m ON s.trade_date = m.trade_date AND m.ticker = 'NSEI'
WHERE s.ticker IN ({{STOCKS}}, '{{CRYPTO}}') GROUP BY s.ticker ORDER BY beta DESC;

-- 30-day rolling volatility (first stock in basket; change the ticker for another)
-- @save F_rolling_vol_30d
SELECT trade_date,
       ROUND(STDDEV(log_ret) OVER (ORDER BY trade_date ROWS BETWEEN 29 PRECEDING AND CURRENT ROW) * 100, 4) AS roll_vol_30_pct
FROM fa_db.market.returns WHERE ticker = '{{S1}}' AND log_ret IS NOT NULL ORDER BY trade_date;

-- ---------- G. ADVANCED ----------
-- 3-sigma outlier days (anomaly flag)
-- @save G_anomaly_days
WITH st AS (SELECT ticker, AVG(log_ret) AS m, STDDEV(log_ret) AS s FROM fa_db.market.returns
            WHERE log_ret IS NOT NULL GROUP BY ticker)
SELECT r.ticker, r.trade_date, ROUND(r.log_ret * 100, 2) AS return_pct, ROUND((r.log_ret - x.m) / NULLIF(x.s, 0), 2) AS z_score
FROM fa_db.market.returns r JOIN st x ON r.ticker = x.ticker
WHERE r.ticker IN ({{STOCKS}}) AND ABS(r.log_ret - x.m) > 3 * x.s
ORDER BY r.ticker, r.trade_date;

-- count per stock
-- @save G_anomaly_counts
WITH st AS (SELECT ticker, AVG(log_ret) AS m, STDDEV(log_ret) AS s FROM fa_db.market.returns
            WHERE log_ret IS NOT NULL GROUP BY ticker)
SELECT r.ticker, COUNT(*) AS outlier_days
FROM fa_db.market.returns r JOIN st x ON r.ticker = x.ticker
WHERE r.ticker IN ({{STOCKS}}) AND ABS(r.log_ret - x.m) > 3 * x.s GROUP BY r.ticker ORDER BY outlier_days DESC;

-- crypto vs stocks: volatility and excess kurtosis
-- @save G_crypto_vs_stocks
WITH b AS (SELECT ticker, COUNT(log_ret) AS n, AVG(log_ret) AS m, STDDEV(log_ret) AS s
           FROM fa_db.market.returns WHERE log_ret IS NOT NULL AND ticker IN ({{STOCKS}}, '{{CRYPTO}}') GROUP BY ticker),
z AS (SELECT r.ticker, SUM(POWER((r.log_ret - b.m) / NULLIF(b.s, 0), 4)) AS s4
      FROM fa_db.market.returns r JOIN b ON r.ticker = b.ticker WHERE r.log_ret IS NOT NULL GROUP BY r.ticker)
SELECT b.ticker, ROUND(b.s * 100, 4) AS volatility_pct,
       ROUND(b.n * (b.n + 1) / NULLIF((b.n - 1) * (b.n - 2) * (b.n - 3), 0) * z.s4
             - 3 * POWER(b.n - 1, 2) / NULLIF((b.n - 2) * (b.n - 3), 0), 3) AS excess_kurtosis
FROM b JOIN z ON b.ticker = z.ticker ORDER BY volatility_pct DESC;
"""


# ============================ 0. ASSIGNMENT =================================
def assignment(R):
    idx = [(R + 13 * k) % 67 for k in range(5)]
    stocks = [MASTER[i] for i in idx]
    crypto = CRYPTOS[R % 4]
    conf = 0.95 if R % 2 == 1 else 0.99
    p = dict(
        R=R, indices=idx, stocks=stocks, crypto=crypto,
        rf=0.06 + (R % 10) * 0.001,
        conf=conf, h=5 + (R % 6),
        cap=0.30 + (R % 5) * 0.05,
        pd=(1 + (R % 5)) / 100,
        recovery=0.55 + (R % 4) * 0.05,
        ead=(5 + (R % 6)) * 100_000,
    )
    p["lgd"] = 1 - p["recovery"]
    return p


def yahoo_symbol(name):
    return name + ".NS"


# ============================ 1. DATA =======================================
def download_real(a):
    import yfinance as yf
    tickers = {yahoo_symbol(s): s for s in a["stocks"]}
    tickers["^NSEI"] = "NSEI"
    tickers[a["crypto"]] = a["crypto"].replace("-", "_")
    frames = []
    for tk, name in tickers.items():
        df = yf.download(tk, start=START, end=END, auto_adjust=True, progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.reset_index()[["Date", "Open", "High", "Low", "Close", "Volume"]]
        df.columns = ["trade_date", "open", "high", "low", "close", "volume"]
        df.insert(0, "ticker", name)
        frames.append(df)
        print(f"  downloaded {name:<12} {len(df):>5} rows")
    return pd.concat(frames, ignore_index=True)


def make_demo(a):
    """Synthetic data for testing the pipeline only."""
    rng = np.random.default_rng(1)
    names = a["stocks"] + ["NSEI", a["crypto"].replace("-", "_")]
    days = pd.bdate_range(START, "2025-10-30")
    n = len(days)
    mkt = rng.standard_t(4, n) * 0.006
    frames = []
    for i, nm in enumerate(names):
        beta = 0.6 + 0.15 * i if nm != "NSEI" else 1.0
        vol = 0.012 + 0.002 * i
        if "USD" in nm:
            vol, beta = 0.035, 0.3
        r = beta * mkt + rng.standard_t(4, n) * vol * 0.7 + 0.0004
        close = 100 * np.exp(np.cumsum(r))
        op = np.r_[close[0], close[:-1]] * (1 + rng.normal(0, 0.002, n))
        hi = np.maximum(op, close) * (1 + abs(rng.normal(0, 0.004, n)))
        lo = np.minimum(op, close) * (1 - abs(rng.normal(0, 0.004, n)))
        d = pd.DataFrame(dict(ticker=nm, trade_date=days, open=op, high=hi, low=lo, close=close,
                              volume=rng.integers(1e5, 1e6, n)))
        if "USD" not in nm:   # fake some missing / duplicate rows so cleaning has work to do
            d.loc[rng.choice(n, 6, replace=False), "close"] = np.nan
            d = pd.concat([d, d.sample(3, random_state=1)])
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


# ============================ 2. CLEANING ===================================
def clean(raw, a):
    """Returns (close_wide, ohlc_dict, report_dict)."""
    rep = {}
    raw = raw.copy()
    for c_ in ["open", "high", "low", "close"]:
        raw[c_] = raw[c_].where(raw[c_] > 0)          # zero prices are bad prints -> missing
    raw["trade_date"] = pd.to_datetime(raw["trade_date"]).dt.tz_localize(None).dt.normalize()
    rep["rows_raw"] = raw.groupby("ticker").size().to_dict()
    rep["missing_close"] = raw.groupby("ticker")["close"].apply(lambda s: int(s.isna().sum())).to_dict()
    dup = raw.duplicated(["ticker", "trade_date"], keep="first")
    rep["duplicates"] = raw[dup].groupby("ticker").size().reindex(raw["ticker"].unique(), fill_value=0).to_dict()
    raw = raw[~dup].sort_values(["ticker", "trade_date"])

    wide = raw.pivot(index="trade_date", columns="ticker", values="close")
    # Align to the trading calendar of NSEI (crypto trades 7 days a week -> keep only Indian trading days)
    cal = wide["NSEI"].dropna().index
    wide = wide.reindex(cal)
    rep["gaps_filled"] = {c: int(wide[c].isna().sum()) for c in wide.columns}
    wide = wide.ffill().bfill()                      # forward-fill PRICES (never returns)
    rep["rows_clean"] = {c: int(wide[c].notna().sum()) for c in wide.columns}
    rep["common_dates"] = len(wide)

    ohlc = {t: g.set_index("trade_date")[["open", "high", "low", "close"]].reindex(cal).ffill()
            for t, g in raw.groupby("ticker")}
    return wide, ohlc, rep


# ============================ 3. ANALYTICS ==================================
def analyse(wide, ohlc, a, out):
    from scipy import stats
    res = {}
    stocks = a["stocks"]
    crypto = a["crypto"].replace("-", "_")
    rets = np.log(wide / wide.shift(1)).dropna()          # log returns
    res["rets"] = rets

    # --- C: descriptive
    desc = pd.DataFrame({
        "mean_%": rets.mean() * 100, "median_%": rets.median() * 100, "std_%": rets.std() * 100,
        "skew": rets.apply(lambda s: stats.skew(s, bias=False)),
        "excess_kurt": rets.apply(lambda s: stats.kurtosis(s, bias=False)),   # same def as Snowflake KURTOSIS
    }).round(4)
    res["desc"] = desc
    res["fattest"] = desc.loc[stocks, "excess_kurt"].idxmax()
    res["calmest"] = desc.loc[stocks, "std_%"].idxmin()

    # --- D: correlation
    corr = rets[stocks].corr().round(3)
    res["corr"] = corr
    pairs = corr.where(np.triu(np.ones(corr.shape), 1).astype(bool)).stack()
    res["corr_max"], res["corr_min"] = (pairs.idxmax(), pairs.max()), (pairs.idxmin(), pairs.min())

    # --- F: portfolio  (done before E because E needs the highest-weight stock)
    mu = rets[stocks].mean() * TRADING_DAYS
    cov = rets[stocks].cov() * TRADING_DAYS
    res["ann_ret"], res["cov"] = mu, cov
    rng = np.random.default_rng(SEED)
    W = rng.dirichlet(np.ones(5), N_PORTFOLIOS * 3)
    W = W[(W <= a["cap"] + 1e-12).all(axis=1)][:N_PORTFOLIOS]
    pr = W @ mu.values
    pv = np.sqrt(np.einsum("ij,jk,ik->i", W, cov.values, W))
    sh = (pr - a["rf"]) / pv
    def pick(i):
        return dict(weights=dict(zip(stocks, W[i].round(4))), ret=pr[i], risk=pv[i], sharpe=sh[i])
    res["minvar"], res["maxsharpe"] = pick(pv.argmin()), pick(sh.argmax())
    res["sim"] = (pv, pr, sh)
    res["n_port"] = len(W)
    mkt = rets["NSEI"]
    res["beta"] = pd.Series({s: np.polyfit(mkt, rets[s], 1)[0] for s in stocks + [crypto]}).round(3)

    # --- E: risk
    top = max(res["maxsharpe"]["weights"], key=res["maxsharpe"]["weights"].get)
    res["top_stock"] = top
    pos, conf, h = 1_000_000, a["conf"], a["h"]
    r = rets[top]
    q = np.percentile(r, (1 - conf) * 100)                 # linear interp == PERCENTILE_CONT
    hs1 = -q * pos
    z = stats.norm.ppf(conf)
    pm1 = (z * r.std() - r.mean()) * pos
    res["var"] = dict(pos=pos, conf=conf, h=h, hist_1d=hs1, hist_h=hs1 * math.sqrt(h),
                      param_1d=pm1, param_h=pm1 * math.sqrt(h), gap_1d=hs1 - pm1, kurt=desc.loc[top, "excess_kurt"])
    el = a["pd"] * a["lgd"] * a["ead"]
    el3 = min(3 * a["pd"], 1) * a["lgd"] * a["ead"]
    res["credit"] = dict(el=el, el_stress=el3, pd3=min(3 * a["pd"], 1), ratio=el3 / el)

    # --- F: rolling vol
    rv = rets[top].rolling(30).std() * 100
    res["rollvol"] = rv
    res["rollvol_stat"] = (rv.min(), rv.max(), rv.mean())

    # --- G: anomalies, crypto
    an = {}
    rows = []
    for s in stocks:
        m, sd = rets[s].mean(), rets[s].std()
        z_ = (rets[s] - m) / sd
        hit = z_[z_.abs() > 3]
        an[s] = len(hit)
        rows += [(s, d.date(), round(rets[s][d] * 100, 2), round(z_[d], 2)) for d in hit.index]
    res["anom_count"] = an
    res["anom_rows"] = pd.DataFrame(rows, columns=["ticker", "date", "return_%", "z_score"])
    res["crypto"] = dict(name=a["crypto"], vol=desc.loc[crypto, "std_%"], kurt=desc.loc[crypto, "excess_kurt"],
                         stock_vol=desc.loc[stocks, "std_%"].mean(), stock_kurt=desc.loc[stocks, "excess_kurt"].mean())

    make_charts(wide, ohlc, rets, res, a, out)
    return res


# ============================ 4. CHARTS =====================================
def make_charts(wide, ohlc, rets, res, a, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    stocks = a["stocks"]
    tag = f"{USN}"

    # base-100
    fig, ax = plt.subplots(figsize=(9, 4.5))
    (wide[stocks] / wide[stocks].iloc[0] * 100).plot(ax=ax)
    ax.set(title=f"Normalised price (base 100 = {wide.index[0].date()})  |  {NAME} ({tag})",
           xlabel="Date", ylabel="Index level (base 100)"); ax.grid(alpha=.3); ax.legend(title="Stock", ncol=5, fontsize=8)
    fig.tight_layout(); fig.savefig(f"{out}/chart_base100.png", dpi=150); plt.close(fig)

    # heatmap
    c = res["corr"]
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(c.values, cmap="RdYlGn", vmin=-1, vmax=1)
    ax.set_xticks(range(5)); ax.set_xticklabels(c.columns, rotation=45, ha="right"); ax.set_yticks(range(5)); ax.set_yticklabels(c.index)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f"{c.values[i, j]:.2f}", ha="center", va="center", fontsize=9)
    ax.set_title(f"Correlation of daily log returns  |  {tag}"); fig.colorbar(im, label="Correlation")
    fig.tight_layout(); fig.savefig(f"{out}/chart_corr_heatmap.png", dpi=150); plt.close(fig)

    # candlestick (last full month in window)
    cs = res["top_stock"]
    d = ohlc[cs]
    month = d.loc["2025-10-01":"2025-10-31"]
    if month.empty:
        month = d.iloc[-21:]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, (dt, row) in enumerate(month.iterrows()):
        col = "green" if row.close >= row.open else "red"
        ax.plot([i, i], [row.low, row.high], color=col, lw=1)
        ax.add_patch(Rectangle((i - .3, min(row.open, row.close)), .6, abs(row.close - row.open) or 0.01, color=col))
    ax.set_xticks(range(len(month))); ax.set_xticklabels([x.strftime("%d-%b") for x in month.index], rotation=60, fontsize=7)
    ax.set(title=f"Candlestick: {cs}, {month.index[0]:%b %Y} (green = up day, red = down day)  |  {tag}", ylabel="Price (INR, adjusted)", xlabel="Trading day")
    ax.grid(alpha=.3); fig.tight_layout(); fig.savefig(f"{out}/chart_candlestick.png", dpi=150); plt.close(fig)

    # efficient frontier
    pv, pr, sh = res["sim"]
    fig, ax = plt.subplots(figsize=(8, 5))
    sc = ax.scatter(pv * 100, pr * 100, c=sh, s=2, cmap="viridis", alpha=.5)
    for k, m, lab in [("minvar", "o", "Min-variance"), ("maxsharpe", "*", "Max-Sharpe")]:
        ax.scatter(res[k]["risk"] * 100, res[k]["ret"] * 100, s=220, marker=m, color="red", edgecolor="k", label=lab, zorder=5)
    ax.set(title=f"Simulated portfolios (weight cap {a['cap']:.0%}, Rf {a['rf']:.1%})  |  {tag}",
           xlabel="Annualised risk (%)", ylabel="Annualised return (%)"); ax.legend(); fig.colorbar(sc, label="Sharpe ratio"); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(f"{out}/chart_frontier.png", dpi=150); plt.close(fig)

    # rolling vol
    fig, ax = plt.subplots(figsize=(9, 3.8))
    res["rollvol"].plot(ax=ax); ax.set(title=f"30-day rolling volatility of {cs}  |  {tag}", xlabel="Date", ylabel="Daily volatility (%)"); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(f"{out}/chart_rollvol.png", dpi=150); plt.close(fig)

    # beta
    fig, ax = plt.subplots(figsize=(7, 3.8))
    b = res["beta"]; ax.bar(b.index, b.values); ax.axhline(1, color="r", ls="--", label="Market (beta = 1)")
    ax.set(title=f"Beta vs NIFTY 50  |  {tag}", ylabel="Beta", xlabel="Instrument"); ax.legend(); plt.xticks(rotation=30)
    fig.tight_layout(); fig.savefig(f"{out}/chart_beta.png", dpi=150); plt.close(fig)


# ============================ 5. SNOWFLAKE ==================================
def snowflake_run(raw, a, out):
    import snowflake.connector
    from snowflake.connector.pandas_tools import write_pandas
    from getpass import getpass
    conn = snowflake.connector.connect(
        account=os.getenv("SNOWFLAKE_ACCOUNT") or input("Snowflake account identifier: "),
        user=os.getenv("SNOWFLAKE_USER") or input("Snowflake user: "),
        password=os.getenv("SNOWFLAKE_PASSWORD") or getpass("Snowflake password: "),
        role="ACCOUNTADMIN")
    cur = conn.cursor()
    for s in ["CREATE WAREHOUSE IF NOT EXISTS fa_wh WAREHOUSE_SIZE='XSMALL' AUTO_SUSPEND=60 AUTO_RESUME=TRUE",
              "CREATE DATABASE IF NOT EXISTS fa_db", "CREATE SCHEMA IF NOT EXISTS fa_db.market",
              "USE WAREHOUSE fa_wh", "USE DATABASE fa_db", "USE SCHEMA market"]:
        cur.execute(s)
    df = raw.copy(); df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.tz_localize(None).dt.strftime("%Y-%m-%d")   # text, so Snowflake does not store it as a number
    ok, _, n, _ = write_pandas(conn, df, table_name="ALL_PRICES_RAW", database="FA_DB", schema="MARKET",
                               quote_identifiers=False, auto_create_table=True, overwrite=True)
    print("Loaded into FA_DB.MARKET.ALL_PRICES_RAW:", ok, n, "rows")
    os.makedirs(f"{out}/snowflake_results", exist_ok=True)
    sql = open(f"{out}/snowflake_queries.sql").read()
    failed = []
    for block in [b.strip() for b in sql.split(";\n") if b.strip()]:
        save = None
        for line in block.splitlines():
            if line.strip().startswith("-- @save"):
                save = line.split("@save")[1].strip()
        label = save or " ".join(l for l in block.splitlines() if not l.strip().startswith("--"))[:60]
        try:
            cur.execute(block)
            if save:
                d = cur.fetch_pandas_all(); d.to_csv(f"{out}/snowflake_results/{save}.csv", index=False)
                print(f"--- {save}\n{d.to_string(index=False)}\n")
        except Exception as e:
            failed.append(label); print(f"!!! FAILED: {label}\n    {str(e)[:300]}\n")
    print("Snowflake queries finished.", "All OK." if not failed else f"FAILED: {failed}")
    conn.close()


def write_sql(a, out):
    stocks = ", ".join(f"'{s}'" for s in a["stocks"])
    c = a["crypto"].replace("-", "_")
    q = round(1 - a["conf"], 2)
    p = a
    tpl = SQL_TEMPLATE
    sql = (tpl.replace("{{STOCKS}}", stocks).replace("{{CRYPTO}}", c).replace("{{Q}}", str(q))
           .replace("{{H}}", str(a["h"])).replace("{{CONF}}", f"{a['conf']:.0%}")
           .replace("{{Z}}", "1.6449" if a["conf"] == 0.95 else "2.3263").replace("{{R}}", str(a["R"])).replace("{{USN}}", USN).replace("{{NAME}}", NAME)
           .replace("{{S1}}", a["stocks"][0]).replace("{{S2}}", a["stocks"][1]))
    open(f"{out}/snowflake_queries.sql", "w").write(sql)


# ============================ 6. REPORT (PDF) ===============================
def build_pdf(a, wide, rep, res, out):
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib import colors
    from reportlab.lib.units import cm
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak

    ss = getSampleStyleSheet()
    H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontSize=14, spaceBefore=8)
    B = ParagraphStyle("B", parent=ss["BodyText"], fontSize=9.5, leading=13)
    NOTE = ParagraphStyle("N", parent=B, textColor=colors.HexColor("#444444"), backColor=colors.HexColor("#F3F6FA"), borderPadding=4)

    def footer(c, d):
        c.saveState(); c.setFont("Helvetica", 8)
        c.drawString(2 * cm, 1.1 * cm, f"{NAME}  |  USN: {USN}  |  Financial Analytics (BCB701) CCA")
        c.drawRightString(A4[0] - 2 * cm, 1.1 * cm, f"Page {d.page}"); c.restoreState()

    def tbl(df, idx=True, w=None):
        d = df.reset_index() if idx else df
        data = [list(map(str, d.columns))] + [[(f"{v:.4g}" if isinstance(v, float) else str(v)) for v in r] for r in d.values]
        t = Table(data, colWidths=w, repeatRows=1)
        t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F3A5F")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                               ("FONTSIZE", (0, 0), (-1, -1), 8), ("GRID", (0, 0), (-1, -1), .3, colors.grey),
                               ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F3F6FA")])]))
        return t

    def img(name, w=15):
        from PIL import Image as PI
        iw, ih = PI.open(f"{out}/{name}").size
        return Image(f"{out}/{name}", width=w * cm, height=w * cm * ih / iw)

    P = lambda t, s=B: Paragraph(t, s)
    stocks, st = a["stocks"], []
    desc, v, cr = res["desc"], res["var"], res["credit"]
    ms, mv = res["maxsharpe"], res["minvar"]
    crypto = a["crypto"].replace("-", "_")
    inr = lambda x: f"Rs {x:,.0f}"

    # cover
    st += [Spacer(1, 2 * cm), P("<b>BMS Institute of Technology and Management</b>", ss["Title"]), P("Financial Analytics (BCB701) - CCA", ss["Heading2"]),
           P("Analysing an Equity Portfolio in Snowflake", ss["Heading3"]), Spacer(1, .5 * cm),
           tbl(pd.DataFrame([["Name", NAME], ["USN", USN], ["Roll number R", a["R"]], ["Stock basket", ", ".join(stocks)],
                             ["Indices", str(a["indices"])], ["Crypto", a["crypto"]],
                             ["Risk-free rate", f"{a['rf']:.1%}"], ["VaR confidence / horizon", f"{a['conf']:.0%} / {a['h']} days"],
                             ["Max single-stock weight", f"{a['cap']:.0%}"],
                             ["Credit PD / recovery (LGD) / EAD", f"{a['pd']:.0%} / {a['recovery']:.0%} ({a['lgd']:.0%}) / Rs {a['ead']:,}"]],
                            columns=["Item", "Value"]), idx=False, w=[6 * cm, 10 * cm]),
           Spacer(1, .5 * cm), P(f'<i>"The basket and parameters in this report are those derived from my roll number R = {a["R"]}, and the analysis is my own."</i>'), PageBreak()]

    # A
    st += [P("A. Data &amp; Platform", H1),
           P(f"Daily data, {START} to 31 Oct 2025, from Yahoo Finance for {', '.join(stocks)}, NIFTY 50 (^NSEI) and {a['crypto']}, loaded into Snowflake table FA_DB.MARKET.ALL_PRICES_RAW."),
           tbl(pd.DataFrame({"Instrument": list(rep["rows_raw"]), "Rows loaded": list(rep["rows_raw"].values())}), idx=False),
           Spacer(1, 4), P("[INSERT SNOWFLAKE SCREENSHOT: databases / tables]", NOTE), Spacer(1, 4),
           P("<b>5 V's (M5).</b> Volume: millions of ticks at institutional scale; Velocity: prices update every second; Variety: equities, index and crypto with different calendars and formats; "
             "Veracity: gaps, duplicates and bad prints had to be cleaned; Value: the cleaned data supports VaR and portfolio decisions. "
             "Snowflake separates storage from compute, so it scales to billions of rows by resizing the warehouse, and pays only while queries run.")]

    # B
    tb = pd.DataFrame({"Instrument": list(rep["rows_raw"]), "Rows before": list(rep["rows_raw"].values()),
                       "Duplicates removed": [rep["duplicates"][k] for k in rep["rows_raw"]],
                       "Missing closes": [rep["missing_close"][k] for k in rep["rows_raw"]],
                       "Gaps filled (after alignment)": [rep["gaps_filled"].get(k, 0) for k in rep["rows_raw"]],
                       "Rows after": [rep["rows_clean"].get(k, 0) for k in rep["rows_raw"]]})
    st += [P("B. Cleaning &amp; Preparation", H1), tbl(tb, idx=False),
           P(f"All instruments were aligned to the {rep['common_dates']} common NSE trading dates (crypto trades 7 days a week, so its weekend rows were dropped). "
             "Log returns r<sub>t</sub> = ln(P<sub>t</sub>/P<sub>t-1</sub>) were computed in SQL with LAG()."),
           P("<b>Why forward-fill prices but not returns:</b> a price is a level, so if a day is missing the last traded price is still the best estimate of where the asset stands. "
             "A return is a change; filling a missing return with the previous return would invent a price move that never happened, and would bias mean, volatility and correlation."), PageBreak()]

    # C
    st += [P("C. Descriptive &amp; Distributional Analysis", H1), tbl(desc.loc[stocks]),
           P(f"<b>Interpretation.</b> {res['fattest']} has the fattest tails (excess kurtosis {desc.loc[res['fattest'], 'excess_kurt']:.2f}; a normal distribution gives 0), "
             f"so extreme moves are far more likely than a bell curve implies and normal-based risk numbers will understate its losses. "
             f"{res['calmest']} is the calmest (daily SD {desc.loc[res['calmest'], 'std_%']:.2f}%)."), Spacer(1, 6)]

    # D
    c = res["corr"]
    st += [P("D. Exploratory Analysis &amp; Visualisation", H1), tbl(c.round(2)), Spacer(1, 4),
           P(f"<b>Interpretation.</b> {res['corr_max'][0][0]} and {res['corr_max'][0][1]} move most together (rho = {res['corr_max'][1]:.2f}); "
             f"{res['corr_min'][0][0]} and {res['corr_min'][0][1]} least (rho = {res['corr_min'][1]:.2f}). The lower the correlation, the more variance is cancelled "
             f"when combining the two, so the least-correlated pair gives the biggest diversification benefit."),
           img("chart_corr_heatmap.png", 9), img("chart_base100.png", 15), img("chart_candlestick.png", 15),
           P(f"<i>Candlestick: [WRITE 2 SENTENCES on the trend, longest candles and what happened that month for {res['top_stock']}.]</i>", NOTE), PageBreak()]

    # E
    st += [P("E. Risk Analytics", H1),
           tbl(pd.DataFrame([["Position", f"Rs {v['pos']:,} in {res['top_stock']} (highest-weight stock in max-Sharpe portfolio)"],
                             [f"Historical VaR {v['conf']:.0%}, 1-day", inr(v["hist_1d"])], [f"Historical VaR, {v['h']}-day (x sqrt {v['h']})", inr(v["hist_h"])],
                             [f"Parametric VaR {v['conf']:.0%}, 1-day", inr(v["param_1d"])], [f"Parametric VaR, {v['h']}-day", inr(v["param_h"])],
                             ["Gap (historical - parametric), 1-day", inr(v["gap_1d"])]], columns=["Measure", "Value"]), idx=False, w=[7 * cm, 9 * cm]),
           P(f"<b>Interpretation.</b> With {v['conf']:.0%} confidence, the position should not lose more than {inr(v['hist_1d'])} in a day (historical method). "
             f"The parametric figure is {'lower' if v['gap_1d'] > 0 else 'higher'} by {inr(abs(v['gap_1d']))}. "
             f"{res['top_stock']} has excess kurtosis {v['kurt']:.2f}: real returns have fatter tails than the normal curve, which the parametric formula ignores, "
             f"so it tends to understate tail losses at high confidence."),
           Spacer(1, 6),
           tbl(pd.DataFrame([["Base case", f"{a['pd']:.0%}", f"{a['lgd']:.0%}", inr(a["ead"]), inr(cr["el"])],
                             ["Stressed (3 x PD)", f"{cr['pd3']:.0%}", f"{a['lgd']:.0%}", inr(a["ead"]), inr(cr["el_stress"])]],
                            columns=["Scenario", "PD", "LGD", "EAD", "Expected loss"]), idx=False),
           P(f"<b>Interpretation.</b> EL = PD x LGD x EAD is linear in PD, so tripling PD triples the loss ({inr(cr['el'])} to {inr(cr['el_stress'])}). "
             f"The real danger in a downturn is that PD and LGD rise together (recoveries fall when many borrowers default), which makes losses grow faster than this linear estimate."), PageBreak()]

    # F
    def wtab(p):
        return {**{k: f"{x:.1%}" for k, x in p["weights"].items()}, "Return": f"{p['ret']:.1%}", "Risk": f"{p['risk']:.1%}", "Sharpe": f"{p['sharpe']:.2f}"}
    pt = pd.DataFrame([wtab(mv), wtab(ms)], index=["Min-variance", "Max-Sharpe"])
    st += [P("F. Portfolio Analytics", H1),
           P(f"{res['n_port']:,} random long-only portfolios (each weight &lt;= {a['cap']:.0%}); Rf = {a['rf']:.1%}; annualised with 252 trading days."),
           tbl(pd.DataFrame({"Stock": stocks, "Ann. return": [f"{x:.1%}" for x in res['ann_ret']], "Beta vs NIFTY": res['beta'][stocks].values}), idx=False),
           Spacer(1, 4), tbl(res["cov"].round(4)), Spacer(1, 4), tbl(pt), img("chart_frontier.png", 13), img("chart_beta.png", 11), img("chart_rollvol.png", 14),
           P(f"<b>Rolling volatility.</b> The 30-day volatility of {res['top_stock']} ranged from {res['rollvol_stat'][0]:.2f}% to {res['rollvol_stat'][1]:.2f}% (mean {res['rollvol_stat'][2]:.2f}%). "
             "Calm and turbulent periods come in clusters (large moves follow large moves), which is volatility clustering and the reason GARCH-type models exist."),
           P(f"<b>Recommendation.</b> A <b>risk-averse</b> investor should hold the minimum-variance portfolio (risk {mv['risk']:.1%}, return {mv['ret']:.1%}). "
             f"An <b>aggressive</b> investor should hold the maximum-Sharpe portfolio (return {ms['ret']:.1%}, risk {ms['risk']:.1%}, Sharpe {ms['sharpe']:.2f}), "
             f"accepting {ms['risk'] - mv['risk']:.1%} extra risk for {ms['ret'] - mv['ret']:.1%} extra return."), PageBreak()]

    # G
    cg = res["crypto"]
    st += [P("G. Advanced Application", H1),
           tbl(pd.DataFrame({"Stock": list(res["anom_count"]), "3-sigma days": list(res["anom_count"].values())}), idx=False),
           P("Outlier days (|z| &gt; 3):"),
           tbl(res["anom_rows"].head(25), idx=False),
           P("<i>[ADD: pick two dates above and write the real-world event, e.g. a Union Budget day, election result day, earnings release, or a global sell-off. Search the date + company name.]</i>", NOTE),
           Spacer(1, 6),
           P(f"<b>Crypto.</b> {cg['name']} has daily volatility {cg['vol']:.2f}% vs {cg['stock_vol']:.2f}% average for the stocks, and excess kurtosis {cg['kurt']:.2f} vs {cg['stock_kurt']:.2f}. "
             "Prediction is especially hard because returns are fat-tailed (rare giant moves dominate), price is driven by sentiment, news and social media rather than cash flows, and there is no fundamental anchor to value it against."),
           P("<b>Reflection.</b> With millions of rows and many assets, Snowflake can scale compute up for heavy jobs such as rolling correlations across thousands of tickers and Monte-Carlo VaR, "
             "and join market data with alternative data such as news or sentiment. On-chain blockchain data (wallet flows, exchange inflows, transaction counts) could add transparent, real-time signals for crypto that stock data cannot offer, "
             "and could support anomaly detection for fraud or wash-trading at scale.")]

    # H
    risky = desc.loc[stocks, "std_%"].idxmax()
    safe = desc.loc[stocks, "std_%"].idxmin()
    div = c.mean().drop(labels=[], errors="ignore").idxmin()
    st += [PageBreak(), P("H. Conclusions &amp; Recommendation", H1),
           P(f"<b>Riskiest / safest.</b> {risky} is the riskiest (daily SD {desc.loc[risky, 'std_%']:.2f}%, beta {res['beta'][risky]:.2f}, {res['anom_count'][risky]} outlier days); "
             f"{safe} is the safest (SD {desc.loc[safe, 'std_%']:.2f}%, beta {res['beta'][safe]:.2f})."),
           P(f"<b>Best diversifier.</b> {div} has the lowest average correlation with the rest of the basket ({c.mean()[div]:.2f})."),
           P(f"<b>Recommended portfolio.</b> Max-Sharpe (Sharpe {ms['sharpe']:.2f}) for growth-seeking investors and min-variance (risk {mv['risk']:.1%}) for conservative ones; "
             f"weights are capped at {a['cap']:.0%} to limit concentration."),
           P(f"<b>Two risks to flag.</b> (1) Fat tails: {res['fattest']} shows kurtosis {desc.loc[res['fattest'], 'excess_kurt']:.1f}, and the normal VaR on {res['top_stock']} differs from historical VaR by {inr(abs(v['gap_1d']))}, so tail losses are under-estimated by normal models. "
             f"(2) Concentration and market risk: the top pair correlation is {res['corr_max'][1]:.2f}, so diversification is weaker than it looks in a sell-off, and past 3-year returns will not repeat."),
           P("<i>Edit these paragraphs in your own words before submitting.</i>", NOTE)]

    SimpleDocTemplate(f"{out}/FA_CCA_Report_{USN}.pdf", pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=2 * cm
                      ).build(st, onFirstPage=footer, onLaterPages=footer)


# ============================ MAIN ==========================================
def main():
    class args: demo, snowflake, out = DEMO, SNOWFLAKE, "outputs"
    a = assignment(R)
    out = args.out + ("_DEMO_DO_NOT_SUBMIT" if args.demo else "")
    os.makedirs(out, exist_ok=True)
    print(f"R = {R}\n  stocks : {a['stocks']}  (indices {a['indices']})\n  crypto : {a['crypto']}")
    print(f"  Rf {a['rf']:.1%} | VaR {a['conf']:.0%} / {a['h']}d | cap {a['cap']:.0%} | PD {a['pd']:.0%}, LGD {a['lgd']:.0%}, EAD {a['ead']:,}")

    raw = make_demo(a) if args.demo else download_real(a)
    raw.to_csv(f"{out}/all_prices.csv", index=False)
    wide, ohlc, rep = clean(raw, a)
    write_sql(a, out)
    if args.snowflake:
        try:
            snowflake_run(raw, a, out)
        except Exception as e:
            print("!!! Snowflake step failed (the Python report will still be built):", str(e)[:400])
    res = analyse(wide, ohlc, a, out)
    res["desc"].to_csv(f"{out}/stats.csv"); res["corr"].to_csv(f"{out}/corr.csv"); res["anom_rows"].to_csv(f"{out}/anomalies.csv", index=False)
    build_pdf(a, wide, rep, res, out)
    print("\nDone. Files in:", out)
    print(res["desc"].loc[a["stocks"]]); print("VaR:", {k: round(x, 1) for k, x in res["var"].items() if isinstance(x, float)})
    print("Min-var:", res["minvar"]); print("Max-Sharpe:", res["maxsharpe"])


main()
