from pathlib import Path
import json
import matplotlib.pyplot as plt
import pandas as pd

from src.data_loader import DB_PATH, SQL_PATH, build_market_database
from src.pfe_engine import simulate_pfe
from src.pricing import default_portfolio
from src.var_backtest import run_var_backtest


OUTPUTS_DIR = Path(__file__).resolve().parent.parent / "outputs"


def generate_charts(pfe_curve: pd.DataFrame, bt_df: pd.DataFrame, out_dir: Path = OUTPUTS_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    # Chart 1: 95% PFE Gross vs. Netted (Baseline vs. Stressed)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for regime, style_gross, style_net in [
        ("baseline", "-", "--"),
        ("stressed", "-", "--"),
    ]:
        sub = pfe_curve[pfe_curve["regime"] == regime]
        ax.plot(
            sub["month"],
            sub["pfe_95_gross_usd"] / 1000.0,
            linestyle=style_gross,
            marker="o",
            label=f"{regime.title()} Gross 95% PFE ($k)",
        )
        ax.plot(
            sub["month"],
            sub["pfe_95_netted_usd"] / 1000.0,
            linestyle=style_net,
            marker="s",
            label=f"{regime.title()} Netted 95% PFE ($k)",
        )

    ax.set_title("12-Month 95% Potential Future Exposure (ISDA Netting)")
    ax.set_xlabel("Horizon (Months)")
    ax.set_ylabel("Exposure ($ Thousands)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "pfe_netting_curve.png", dpi=150)
    plt.close(fig)

    # Chart 2: 1-Day 99% VaR Backtest & Tail Breaches
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = range(len(bt_df))
    ax.plot(x, bt_df["loss_usd"] / 1000.0, label="Actual Daily Loss ($k)", alpha=0.75)
    ax.plot(x, bt_df["var_99_normal_usd"] / 1000.0, label="99% VaR Normal ($k)", linestyle="--")
    ax.plot(x, bt_df["var_99_t_usd"] / 1000.0, label="99% VaR Student-t ($k)", linestyle=":")

    breach_idx = [i for i, b in enumerate(bt_df["breach_normal"]) if b == 1]
    if breach_idx:
        breach_vals = [bt_df["loss_usd"].iloc[i] / 1000.0 for i in breach_idx]
        ax.scatter(breach_idx, breach_vals, color="red", zorder=5, label="Normal VaR Breach")

    ax.set_title("99% VaR Backtest (Normal vs. Fat-Tail Benchmark)")
    ax.set_xlabel("Backtest Day Index")
    ax.set_ylabel("Loss / VaR ($ Thousands)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "var_backtest_breaches.png", dpi=150)
    plt.close(fig)


def run_all(db_path: Path = DB_PATH, sql_path: Path = SQL_PATH, out_dir: Path = OUTPUTS_DIR) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    trades = default_portfolio()

    returns_df = build_market_database(db_path=db_path, sql_path=sql_path)
    pfe_res = simulate_pfe(trades=trades, db_path=db_path, n_scenarios=2000, horizon_months=12)
    var_res = run_var_backtest(trades=trades, db_path=db_path, window_days=250, confidence=0.99)

    pfe_res["curve"].to_csv(out_dir / "pfe_curve.csv", index=False)
    var_res["backtest"].to_csv(out_dir / "var_backtest_results.csv", index=False)
    generate_charts(pfe_res["curve"], var_res["backtest"], out_dir=out_dir)

    summary = {
        "return_rows": int(len(returns_df)),
        "pfe_metrics": pfe_res["metrics"],
        "var_metrics": var_res["metrics"],
    }
    (out_dir / "summary_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    result = run_all()
    print("=== PIPELINE COMPLETE ===")
    print("PFE Metrics:", json.dumps(result["pfe_metrics"], indent=2))
    print("VaR Metrics:", json.dumps(result["var_metrics"], indent=2))