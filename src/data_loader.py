from pathlib import Path
import duckdb
import numpy as np
import pandas as pd
import yfinance as yf


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "data" / "risk_engine.duckdb"
SQL_PATH = PROJECT_ROOT / "sql" / "queries.sql"

SERIES_CONFIG = {
    "USDINR=X": ("FX", "SPOT", "USDINR"),
    "EURUSD=X": ("FX", "SPOT", "EURUSD"),
    "USDJPY=X": ("FX", "SPOT", "USDJPY"),
    "^IRX": ("RATES", "1Y", "USD_1Y"),
    "^FVX": ("RATES", "5Y", "USD_5Y"),
    "^TNX": ("RATES", "10Y", "USD_10Y"),
}


def _generate_fallback_quotes(start_date: str = "2022-01-01", end_date: str = "2026-12-01") -> pd.DataFrame:
    rng = np.random.default_rng(42)
    dates = pd.bdate_range(start=start_date, end=end_date)
    n = len(dates)

    base_levels = {
        "USDINR": 82.5,
        "EURUSD": 1.08,
        "USDJPY": 145.0,
        "USD_1Y": 4.25,
        "USD_5Y": 4.00,
        "USD_10Y": 4.15,
    }
    daily_vols = {
        "USDINR": 0.0035,
        "EURUSD": 0.0055,
        "USDJPY": 0.0065,
        "USD_1Y": 0.015,
        "USD_5Y": 0.018,
        "USD_10Y": 0.017,
    }

    rows = []
    for code, (_, tenor, _) in (
        ("USDINR", ("FX", "SPOT", "USDINR")),
        ("EURUSD", ("FX", "SPOT", "EURUSD")),
        ("USDJPY", ("FX", "SPOT", "USDJPY")),
        ("USD_1Y", ("RATES", "1Y", "USD_1Y")),
        ("USD_5Y", ("RATES", "5Y", "USD_5Y")),
        ("USD_10Y", ("RATES", "10Y", "USD_10Y")),
    ):
        shocks = rng.normal(0.0, daily_vols[code], size=n)
        levels = base_levels[code] * np.exp(np.cumsum(shocks))
        asset_class = "FX" if code in {"USDINR", "EURUSD", "USDJPY"} else "RATES"
        for dt, val in zip(dates, levels):
            rows.append(
                {
                    "obs_date": dt.date(),
                    "series_id": code,
                    "asset_class": asset_class,
                    "tenor": tenor,
                    "quote_value": float(val),
                }
            )
    return pd.DataFrame(rows)


def fetch_market_data(start_date: str = "2022-01-01", end_date: str = "2026-12-01") -> pd.DataFrame:
    records = []
    for ticker, (asset_class, tenor, series_id) in SERIES_CONFIG.items():
        try:
            df = yf.download(ticker, start=start_date, end=end_date, progress=False, auto_adjust=True)
            if df is None or df.empty:
                continue
            close_series = df["Close"]
            if isinstance(close_series, pd.DataFrame):
                close_series = close_series.iloc[:, 0]
            close_series = close_series.dropna()
            for dt, val in close_series.items():
                records.append(
                    {
                        "obs_date": pd.Timestamp(dt).date(),
                        "series_id": series_id,
                        "asset_class": asset_class,
                        "tenor": tenor,
                        "quote_value": float(val),
                    }
                )
        except Exception:
            continue

    quotes_df = pd.DataFrame(records)
    if quotes_df.empty or quotes_df["series_id"].nunique() < 3:
        return _generate_fallback_quotes(start_date=start_date, end_date=end_date)
    return quotes_df.drop_duplicates(subset=["obs_date", "series_id"]).sort_values(["series_id", "obs_date"])


def build_market_database(db_path: Path = DB_PATH, sql_path: Path = SQL_PATH) -> pd.DataFrame:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    quotes_df = fetch_market_data()

    con = duckdb.connect(str(db_path))
    try:
        con.execute("DROP TABLE IF EXISTS market_quotes;")
        con.execute(
            """
            CREATE TABLE market_quotes (
                obs_date DATE,
                series_id VARCHAR,
                asset_class VARCHAR,
                tenor VARCHAR,
                quote_value DOUBLE
            );
            """
        )
        con.register("quotes_df", quotes_df)
        con.execute("INSERT INTO market_quotes SELECT * FROM quotes_df;")

        sql_script = sql_path.read_text(encoding="utf-8")
        con.execute(sql_script)

        returns_df = con.execute("SELECT * FROM v_market_returns ORDER BY obs_date, series_id").fetchdf()
    finally:
        con.close()

    return returns_df


if __name__ == "__main__":
    df = build_market_database()
    print(f"Loaded {len(df)} return rows across {df['series_id'].nunique()} series.")
    print(df.tail(10))