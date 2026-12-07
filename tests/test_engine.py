from src.pricing import Trade, price_portfolio_mtm
from src.var_backtest import kupiec_proportion_of_failures


def test_isda_netting_reduces_positive_exposure():
    trades = [
        Trade("T1", "CPTY_1", "FX_FORWARD", "USDINR", 1_000_000.0, 0.5, 83.0, 1.0),
        Trade("T2", "CPTY_1", "FX_FORWARD", "USDINR", 1_000_000.0, 0.5, 83.0, -1.0),
    ]
    state = {"USDINR": 85.0, "USD_1Y": 4.5, "USD_5Y": 4.2, "USD_10Y": 4.3}
    df = price_portfolio_mtm(trades, state)

    gross_total = float(df["gross_exposure_usd"].sum())
    netted_total = float(df["netted_exposure_usd"].iloc[0])

    assert gross_total > 0
    assert netted_total < gross_total


def test_kupiec_test_returns_valid_statistics():
    res = kupiec_proportion_of_failures(n_obs=250, n_breaches=3, alpha=0.01)
    assert res["lr_uc"] >= 0.0
    assert 0.0 <= res["p_value"] <= 1.0
    assert abs(res["expected_breaches"] - 2.5) < 1e-9