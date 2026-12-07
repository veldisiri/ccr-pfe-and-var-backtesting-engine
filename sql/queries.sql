-- Compute daily log returns and rolling 20-day volatility using SQL window functions
CREATE OR REPLACE VIEW v_market_returns AS
WITH ordered_quotes AS (
    SELECT
        CAST(obs_date AS DATE) AS obs_date,
        series_id,
        asset_class,
        tenor,
        CAST(quote_value AS DOUBLE) AS quote_value,
        LAG(CAST(quote_value AS DOUBLE)) OVER (
            PARTITION BY series_id
            ORDER BY CAST(obs_date AS DATE)
        ) AS prev_quote
    FROM market_quotes
    WHERE quote_value IS NOT NULL AND CAST(quote_value AS DOUBLE) > 0
),
daily_returns AS (
    SELECT
        obs_date,
        series_id,
        asset_class,
        tenor,
        quote_value,
        prev_quote,
        CASE
            WHEN prev_quote IS NOT NULL AND prev_quote > 0 THEN LN(quote_value / prev_quote)
            ELSE NULL
        END AS log_return
    FROM ordered_quotes
)
SELECT
    obs_date,
    series_id,
    asset_class,
    tenor,
    quote_value,
    log_return,
    AVG(log_return) OVER (
        PARTITION BY series_id
        ORDER BY obs_date
        ROWS BETWEEN 19 PRECEDING AND CURRENT ROW
    ) AS rolling_20d_mean_ret,
    STDDEV_SAMP(log_return) OVER (
        PARTITION BY series_id
        ORDER BY obs_date
        ROWS BETWEEN 19 PRECEDING AND CURRENT ROW
    ) AS rolling_20d_vol
FROM daily_returns
WHERE log_return IS NOT NULL;