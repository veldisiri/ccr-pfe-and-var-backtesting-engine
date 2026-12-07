# Counterparty Exposure (PFE) & Market Risk (VaR) Backtesting Engine

End-to-end risk analytics and model validation pipeline in Python and SQL for a multi-currency derivatives portfolio (FX Forwards and Interest Rate Swaps).

## Project Structure

- `sql/queries.sql` — SQL window functions (`LAG`, rolling mean/volatility) over historical market quotes in DuckDB
- `src/data_loader.py` — Market data ingestion (with fallback generator) and DuckDB database builder
- `src/pricing.py` — Mark-to-Market (MtM) pricing for FX Forwards and Interest Rate Swaps under ISDA netting
- `src/pfe_engine.py` — 2,000-scenario correlated Monte Carlo simulation for 95% PFE (baseline vs. stressed)
- `src/var_backtest.py` — 1-day 99% VaR and Expected Shortfall backtest with Kupiec proportion-of-failures test
- `src/run_pipeline.py` — End-to-end runner generating CSVs, summary JSON, and charts in `outputs/`
- `tests/test_engine.py` — Unit tests for ISDA netting and Kupiec statistics

## How to Run

```powershell
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe -m src.run_pipeline