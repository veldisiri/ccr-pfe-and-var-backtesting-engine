from pathlib import Path
import duckdb
import numpy as np
import pandas as pd
from scipy.stats import chi2, norm, t as student_t

from src.data_loader import DB_PATH
from src.pricing import Trade, default_portfolio, price_trade_mtm


def kupiec_proportion_of_failures(n_obs: int, n_breaches: int, alpha: float = 0.01) -> dict[str, float]:
    """Kupiec unconditional coverage likelihood-ratio test (LR_uc)."""
    if n_obs <= 0:
        return {"lr_uc": 0.0, "p_value": 1.0, "expected_breaches": 0.0, "actual_breach_rate": 0.0}

    p_hat = float(np.clip(n_breaches / n_obs, 1e-12, 1.0 - 1e-12))
    p0 = float(np.clip(alpha, 1e-12, 1.0 - 1e-12))

    if n_breaches == 0:
        lr_uc = -2.0 * n_obs * np.log(1.0 - p0)
    elif n_breaches == n_obs:
        lr_uc = -2.0 * n_obs * np.log(p0)
    else:
        log_l0 = (n_obs - n_breaches) * np.log(1.0 - p0) + n_breaches * np.log(p0)
        log_l1 = (n_obs - n_breaches) * np.log(1.0 - p_hat) + n_breaches * np.log(p_hat)
        lr_uc = max(0.0, -2.0 * (log_l0 - log_l1))

    p_val = float(1.0 - chi2.cdf(lr_uc, df=1))
    return {
        "lr_uc": float(lr_uc),
        "p_value": p_val,
        "expected_breaches": float(n_obs * alpha),
        "actual_breach_rate": float(n_breaches / n_obs),
    }


def compute_historical_pnl(trades: list[Trade], db_path: Path = DB_PATH) -> pd.DataFrame:
    """Compute daily portfolio P&L (in USD, where negative = loss) from historical market quotes."""
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        quotes_df = con.execute(
            """
            SELECT obs_date, series_id, quote_value
            FROM market_quotes
            ORDER BY obs_date, series_id
            """
        ).fetchdf()
    finally:
        con.close()

    wide = quotes_df.pivot(index="obs_date", columns="series_id", values="quote_value").sort_index().ffill().dropna()
    dates = list(wide.index)
    mtm_series = []

    for dt, row in wide.iterrows():
        state = {col: float(row[col]) for col in wide.columns}
        total_mtm = sum(price_trade_mtm(t, state) for t in trades)
        mtm_series.append({"obs_date": dt, "portfolio_mtm_usd": total_mtm})

    pnl_df = pd.DataFrame(mtm_series)
    pnl_df["pnl_usd"] = pnl_df["portfolio_mtm_usd"].diff()
    return pnl_df.dropna().reset_index(drop=True)


def run_var_backtest(
    trades: list[Trade] | None = None,
    db_path: Path = DB_PATH,
    window_days: int = 250,
    confidence: float = 0.99,
    df_t: float = 5.0,
) -> dict[str, pd.DataFrame | dict[str, float]]:
    if trades is None:
        trades = default_portfolio()

    pnl_df = compute_historical_pnl(trades, db_path=db_path)
    alpha = 1.0 - confidence

    # Select the most volatile rolling 250-day window (or full series if shorter)
    if len(pnl_df) > window_days:
        rolling_vol = pnl_df["pnl_usd"].rolling(window_days).std()
        end_idx = int(rolling_vol.idxmax())
        start_idx = max(0, end_idx - window_days + 1)
        win_df = pnl_df.iloc[start_idx : end_idx + 1].copy().reset_index(drop=True)
    else:
        win_df = pnl_df.copy().reset_index(drop=True)

    # Use expanding/rolling pre-estimation where possible; for clean 250-day evaluation,
    # estimate parameters up to day t-1 (with a 30-day minimum warm-up)
    min_warmup = min(30, max(5, len(win_df) // 5))
    z_norm = float(norm.ppf(confidence))
    es_norm_mult = float(norm.pdf(norm.ppf(alpha)) / alpha)

    t_q = float(student_t.ppf(confidence, df=df_t))
    t_scale_adjust = np.sqrt((df_t - 2.0) / df_t)
    es_t_mult = float(
        (student_t.pdf(student_t.ppf(alpha, df=df_t), df=df_t) / alpha)
        * ((df_t + (student_t.ppf(alpha, df=df_t) ** 2)) / (df_t - 1.0))
        * t_scale_adjust
    )

    records = []
    for i in range(min_warmup, len(win_df)):
        hist_pnl = win_df["pnl_usd"].iloc[:i].to_numpy(dtype=float)
        mu = float(np.mean(hist_pnl))
        sigma = max(float(np.std(hist_pnl, ddof=1)), 1e-6)

        actual_pnl = float(win_df["pnl_usd"].iloc[i])
        actual_loss = max(-actual_pnl, 0.0)

        # Positive loss numbers for VaR & Expected Shortfall
        var_normal = max(-(mu - z_norm * sigma), 0.0)
        es_normal = max(-(mu - es_norm_mult * sigma), 0.0)

        var_t = max(-(mu - t_q * t_scale_adjust * sigma), 0.0)
        es_t = max(-(mu - es_t_mult * sigma), 0.0)

        records.append(
            {
                "obs_date": win_df["obs_date"].iloc[i],
                "pnl_usd": actual_pnl,
                "loss_usd": actual_loss,
                "var_99_normal_usd": var_normal,
                "es_99_normal_usd": es_normal,
                "breach_normal": int(actual_loss > var_normal),
                "var_99_t_usd": var_t,
                "es_99_t_usd": es_t,
                "breach_t": int(actual_loss > var_t),
            }
        )

    bt_df = pd.DataFrame(records)
    n_test = len(bt_df)
    breaches_norm = int(bt_df["breach_normal"].sum())
    breaches_t = int(bt_df["breach_t"].sum())

    kupiec_norm = kupiec_proportion_of_failures(n_test, breaches_norm, alpha=alpha)
    kupiec_t = kupiec_proportion_of_failures(n_test, breaches_t, alpha=alpha)

    metrics = {
        "backtest_days": float(n_test),
        "normal_breaches": float(breaches_norm),
        "normal_breach_rate_pct": kupiec_norm["actual_breach_rate"] * 100.0,
        "normal_kupiec_lr_uc": kupiec_norm["lr_uc"],
        "normal_kupiec_pvalue": kupiec_norm["p_value"],
        "student_t_breaches": float(breaches_t),
        "student_t_breach_rate_pct": kupiec_t["actual_breach_rate"] * 100.0,
        "student_t_kupiec_lr_uc": kupiec_t["lr_uc"],
        "student_t_kupiec_pvalue": kupiec_t["p_value"],
        "avg_var_99_normal_usd": float(bt_df["var_99_normal_usd"].mean()),
        "avg_es_99_normal_usd": float(bt_df["es_99_normal_usd"].mean()),
        "avg_var_99_t_usd": float(bt_df["var_99_t_usd"].mean()),
        "avg_es_99_t_usd": float(bt_df["es_99_t_usd"].mean()),
    }
    return {"backtest": bt_df, "metrics": metrics}


if __name__ == "__main__":
    res = run_var_backtest()
    print("VaR & Kupiec Backtest Metrics:")
    for k, v in res["metrics"].items():
        print(f"  {k}: {v:,.2f}" if "usd" in k else f"  {k}: {v:.4f}")
    print("\nRecent Backtest Rows:")
    print(res["backtest"].tail(5))