from pathlib import Path
import duckdb
import numpy as np
import pandas as pd

from src.data_loader import DB_PATH
from src.pricing import Trade, default_portfolio, price_trade_mtm


def _load_latest_state_and_cov(db_path: Path = DB_PATH) -> tuple[dict[str, float], list[str], np.ndarray]:
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        quotes_df = con.execute(
            """
            SELECT series_id, quote_value
            FROM market_quotes
            QUALIFY ROW_NUMBER() OVER (PARTITION BY series_id ORDER BY obs_date DESC) = 1
            """
        ).fetchdf()

        returns_df = con.execute(
            """
            SELECT obs_date, series_id, log_return
            FROM v_market_returns
            ORDER BY obs_date, series_id
            """
        ).fetchdf()
    finally:
        con.close()

    base_state = {row["series_id"]: float(row["quote_value"]) for _, row in quotes_df.iterrows()}
    pivot_ret = returns_df.pivot(index="obs_date", columns="series_id", values="log_return").dropna()
    series_order = list(pivot_ret.columns)
    cov_matrix = pivot_ret.cov().to_numpy(dtype=float)

    # Ensure positive semi-definite covariance for Cholesky decomposition
    eigvals, eigvecs = np.linalg.eigh(cov_matrix)
    eigvals = np.maximum(eigvals, 1e-10)
    cov_psd = eigvecs @ np.diag(eigvals) @ eigvecs.T

    return base_state, series_order, cov_psd


def _stress_covariance(cov_matrix: np.ndarray, corr_multiplier: float = 1.35, vol_multiplier: float = 1.25) -> np.ndarray:
    stds = np.sqrt(np.diag(cov_matrix))
    denom = np.outer(stds, stds)
    corr = np.divide(cov_matrix, denom, out=np.zeros_like(cov_matrix), where=denom > 0)
    np.fill_diagonal(corr, 1.0)

    stressed_corr = np.clip(corr * corr_multiplier, -0.95, 0.95)
    np.fill_diagonal(stressed_corr, 1.0)

    stressed_stds = stds * vol_multiplier
    stressed_cov = np.outer(stressed_stds, stressed_stds) * stressed_corr
    eigvals, eigvecs = np.linalg.eigh(stressed_cov)
    eigvals = np.maximum(eigvals, 1e-10)
    return eigvecs @ np.diag(eigvals) @ eigvecs.T


def simulate_pfe(
    trades: list[Trade] | None = None,
    db_path: Path = DB_PATH,
    n_scenarios: int = 2000,
    horizon_months: int = 12,
    steps_per_month: int = 21,
    seed: int = 42,
) -> dict[str, pd.DataFrame | dict[str, float]]:
    if trades is None:
        trades = default_portfolio()

    base_state, series_order, cov_base = _load_latest_state_and_cov(db_path)
    cov_stress = _stress_covariance(cov_base, corr_multiplier=1.35, vol_multiplier=1.25)

    total_steps = horizon_months * steps_per_month
    dt_years = 1.0 / (horizon_months * steps_per_month)
    rng = np.random.default_rng(seed)

    def _run_regime(cov_mat: np.ndarray, label: str) -> tuple[pd.DataFrame, dict[str, float]]:
        chol = np.linalg.cholesky(cov_mat)
        # z shape: (n_scenarios, total_steps, n_series)
        z = rng.standard_normal((n_scenarios, total_steps, len(series_order)))
        daily_shocks = np.einsum("ij,stj->sti", chol, z)
        cum_log_shocks = np.cumsum(daily_shocks, axis=1)

        # Sample monthly checkpoints (including month 0 = current state)
        month_indices = [0] + [m * steps_per_month - 1 for m in range(1, horizon_months + 1)]
        records = []

        peak_gross_95 = 0.0
        peak_netted_95 = 0.0

        for m_idx, step_idx in enumerate(month_indices):
            gross_exp_paths = np.zeros(n_scenarios, dtype=float)
            net_mtm_paths = np.zeros(n_scenarios, dtype=float)

            for s in range(n_scenarios):
                state_s = dict(base_state)
                if step_idx >= 0:
                    for k_idx, ser in enumerate(series_order):
                        shift = float(cum_log_shocks[s, step_idx, k_idx])
                        if ser.startswith("USD_"):
                            # Yield shifts modeled additively in percentage points scaled by vol
                            state_s[ser] = max(base_state[ser] * np.exp(shift), 0.05)
                        else:
                            state_s[ser] = max(base_state[ser] * np.exp(shift), 1e-6)

                # Adjust remaining maturity slightly as horizon advances
                elapsed_years = 0.0 if step_idx < 0 else (step_idx + 1) * dt_years
                trade_mtms = []
                for t in trades:
                    rem_mat = max(t.maturity_years - elapsed_years, 0.05)
                    t_rem = Trade(
                        trade_id=t.trade_id,
                        counterparty=t.counterparty,
                        instrument=t.instrument,
                        currency_pair_or_ccy=t.currency_pair_or_ccy,
                        notional=t.notional,
                        maturity_years=rem_mat,
                        strike_or_fixed_rate=t.strike_or_fixed_rate,
                        position_sign=t.position_sign,
                    )
                    trade_mtms.append(price_trade_mtm(t_rem, state_s))

                mtm_arr = np.array(trade_mtms, dtype=float)
                gross_exp_paths[s] = float(np.sum(np.maximum(mtm_arr, 0.0)))
                net_mtm_paths[s] = float(np.sum(mtm_arr))

            netted_exp_paths = np.maximum(net_mtm_paths, 0.0)
            pfe_gross_95 = float(np.percentile(gross_exp_paths, 95))
            pfe_netted_95 = float(np.percentile(netted_exp_paths, 95))

            peak_gross_95 = max(peak_gross_95, pfe_gross_95)
            peak_netted_95 = max(peak_netted_95, pfe_netted_95)

            records.append(
                {
                    "regime": label,
                    "month": m_idx,
                    "pfe_95_gross_usd": pfe_gross_95,
                    "pfe_95_netted_usd": pfe_netted_95,
                    "netting_benefit_pct": (
                        ((pfe_gross_95 - pfe_netted_95) / pfe_gross_95) * 100.0 if pfe_gross_95 > 0 else 0.0
                    ),
                }
            )

        peak_reduction_pct = (
            ((peak_gross_95 - peak_netted_95) / peak_gross_95) * 100.0 if peak_gross_95 > 0 else 0.0
        )
        summary = {
            f"{label}_peak_gross_pfe_95_usd": peak_gross_95,
            f"{label}_peak_netted_pfe_95_usd": peak_netted_95,
            f"{label}_peak_netting_reduction_pct": peak_reduction_pct,
        }
        return pd.DataFrame(records), summary

    base_curve, base_summary = _run_regime(cov_base, "baseline")
    stress_curve, stress_summary = _run_regime(cov_stress, "stressed")

    curve_df = pd.concat([base_curve, stress_curve], ignore_index=True)
    metrics = {**base_summary, **stress_summary, "n_scenarios": float(n_scenarios)}
    return {"curve": curve_df, "metrics": metrics}


if __name__ == "__main__":
    res = simulate_pfe()
    print("PFE Summary Metrics:")
    for k, v in res["metrics"].items():
        print(f"  {k}: {v:,.2f}" if "usd" in k else f"  {k}: {v:.2f}")
    print("\n12-Month Curve Tail:")
    print(res["curve"].tail(8))