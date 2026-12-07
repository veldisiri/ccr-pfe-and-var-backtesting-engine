from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Trade:
    trade_id: str
    counterparty: str
    instrument: str  # "FX_FORWARD" or "IRS"
    currency_pair_or_ccy: str  # e.g., "USDINR", "EURUSD", "USDJPY", or "USD"
    notional: float  # in USD equivalent
    maturity_years: float
    strike_or_fixed_rate: float  # forward rate for FX_FORWARD; annual fixed rate for IRS
    position_sign: float  # +1.0 for receive/long base, -1.0 for pay/short base


def default_portfolio() -> list[Trade]:
    """Sample multi-currency derivatives book under one ISDA counterparty."""
    cpty = "CPTY_ALPHA"
    return [
        Trade(
            trade_id="FXFWD_01",
            counterparty=cpty,
            instrument="FX_FORWARD",
            currency_pair_or_ccy="USDINR",
            notional=2_000_000.0,
            maturity_years=0.5,
            strike_or_fixed_rate=84.50,
            position_sign=1.0,
        ),
        Trade(
            trade_id="FXFWD_02",
            counterparty=cpty,
            instrument="FX_FORWARD",
            currency_pair_or_ccy="EURUSD",
            notional=1_500_000.0,
            maturity_years=0.75,
            strike_or_fixed_rate=1.09,
            position_sign=-1.0,
        ),
        Trade(
            trade_id="FXFWD_03",
            counterparty=cpty,
            instrument="FX_FORWARD",
            currency_pair_or_ccy="USDJPY",
            notional=1_250_000.0,
            maturity_years=1.0,
            strike_or_fixed_rate=152.00,
            position_sign=1.0,
        ),
        Trade(
            trade_id="IRS_01",
            counterparty=cpty,
            instrument="IRS",
            currency_pair_or_ccy="USD",
            notional=3_000_000.0,
            maturity_years=2.0,
            strike_or_fixed_rate=0.041,  # 4.10% fixed coupon
            position_sign=1.0,  # +1 = pay fixed / receive floating
        ),
        Trade(
            trade_id="IRS_02",
            counterparty=cpty,
            instrument="IRS",
            currency_pair_or_ccy="USD",
            notional=2_500_000.0,
            maturity_years=3.0,
            strike_or_fixed_rate=0.043,  # 4.30% fixed coupon
            position_sign=-1.0,  # -1 = receive fixed / pay floating
        ),
    ]


def _discount_factor(rate_pct: float, tenor_years: float) -> float:
    r = max(float(rate_pct) / 100.0, 0.0001)
    t = max(float(tenor_years), 0.0)
    return float(np.exp(-r * t))


def interpolate_yield(state: dict[str, float], tenor_years: float) -> float:
    """Interpolate yield (in %) across available USD tenors (1Y, 5Y, 10Y)."""
    known_tenors = np.array([1.0, 5.0, 10.0], dtype=float)
    known_rates = np.array(
        [
            state.get("USD_1Y", 4.25),
            state.get("USD_5Y", 4.00),
            state.get("USD_10Y", 4.15),
        ],
        dtype=float,
    )
    return float(np.interp(np.clip(tenor_years, 1.0, 10.0), known_tenors, known_rates))


def price_trade_mtm(trade: Trade, state: dict[str, float]) -> float:
    """Compute mark-to-market value (in USD) for a single trade under a market state."""
    r_dom = interpolate_yield(state, trade.maturity_years)
    df_dom = _discount_factor(r_dom, trade.maturity_years)

    if trade.instrument == "FX_FORWARD":
        spot = float(state.get(trade.currency_pair_or_ccy, trade.strike_or_fixed_rate))
        # Simplified foreign rate spread around domestic yield
        r_for = r_dom + 0.50 if trade.currency_pair_or_ccy == "USDINR" else max(r_dom - 0.75, 0.25)
        df_for = _discount_factor(r_for, trade.maturity_years)
        forward_fair = spot * (df_for / df_dom)
        rel_move = (forward_fair - trade.strike_or_fixed_rate) / max(trade.strike_or_fixed_rate, 1e-8)
        return float(trade.position_sign * trade.notional * rel_move * df_dom)

    if trade.instrument == "IRS":
        # Present value of floating leg (~par when yield matches) minus fixed leg annuity
        par_rate = r_dom / 100.0
        n_payments = max(int(round(trade.maturity_years)), 1)
        dt = trade.maturity_years / n_payments
        annuity = sum(
            dt * _discount_factor(interpolate_yield(state, (i + 1) * dt), (i + 1) * dt)
            for i in range(n_payments)
        )
        # position_sign = +1 means pay fixed / receive floating
        swap_pv = trade.position_sign * trade.notional * (par_rate - trade.strike_or_fixed_rate) * annuity
        return float(swap_pv)

    raise ValueError(f"Unsupported instrument: {trade.instrument}")


def price_portfolio_mtm(trades: list[Trade], state: dict[str, float]) -> pd.DataFrame:
    rows = []
    for t in trades:
        mtm = price_trade_mtm(t, state)
        rows.append(
            {
                "trade_id": t.trade_id,
                "counterparty": t.counterparty,
                "instrument": t.instrument,
                "mtm_usd": mtm,
                "gross_exposure_usd": max(mtm, 0.0),
            }
        )
    df = pd.DataFrame(rows)
    net_mtm = float(df["mtm_usd"].sum())
    df["netted_exposure_usd"] = max(net_mtm, 0.0)
    return df