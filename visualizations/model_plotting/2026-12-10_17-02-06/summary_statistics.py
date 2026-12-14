"""Summary statistics of ``models/2026-12-10_17-02-06``, the baseline and 100% equity over 2015-2019.

The 2014 warm-up is treated as one lump sum invested at the end of 2014 (the first observation, valued by
``compute_portfolio_metrics`` as an initial outflow); the monthly contributions of 2015-2019 follow. Monthly
data, so ``periods_per_year`` is 12. The beta benchmark is built from the equity ticker's monthly returns.
The risk-free rate is the VFISX adjusted close, downloaded from Yahoo.

Run from the repository root with
``.venv/Scripts/python.exe visualizations/model_plotting/2026-12-10_17-02-06/summary_statistics.py``.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd

OUTPUT_DIR = Path(__file__).resolve().parent
REPO_ROOT = OUTPUT_DIR.parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from strategies.baseline import SETTINGS_PATH, load_settings
from utils.data_loader.data_loader import DataLoader
from utils.model_plotting.model_plotting import _read_metadata
from utils.portfolio_env.portfolio_env import WARMUP_MONTHS
from utils.summary_statistics.calculate_summary import compute_portfolio_metrics

MODEL_DIR = REPO_ROOT / "models" / OUTPUT_DIR.name
PERIODS_PER_YEAR = 12
STRATEGIES = {"rl_value": "RL agent", "baseline_value": "Baseline", "all_equity_value": "100% equity"}
BENCHMARK = "benchmark"
RISK_FREE_TICKER = "VFISX"


def risk_free_history(index: pd.DatetimeIndex, ticker: str = RISK_FREE_TICKER) -> pd.Series:
    """Month-end adjusted closes (dividends reinvested) of ``ticker``, matched to ``index`` by calendar month."""
    import yfinance as yf

    start = (index[0] - pd.offsets.MonthBegin(2)).strftime("%Y-%m-%d")
    end = (index[-1] + pd.offsets.MonthBegin(1)).strftime("%Y-%m-%d")
    raw = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)["Close"]
    raw = raw.squeeze(axis=1) if isinstance(raw, pd.DataFrame) else raw
    monthly = raw.dropna().groupby(raw.dropna().index.to_period("M")).last()
    values = monthly.reindex(index.to_period("M"))
    if values.isna().any():
        raise ValueError(f"{ticker} has no price for some months of the period")
    return pd.Series(values.to_numpy(dtype=float), index=index)


def _comparison_module():
    """Load the sibling plotting script, whose folder name is not importable."""
    path = OUTPUT_DIR / "plot_all_equity_comparison.py"
    spec = importlib.util.spec_from_file_location("plot_all_equity_comparison", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def strategy_values(model_dir: Path | str = MODEL_DIR, loader: DataLoader | None = None) -> pd.DataFrame:
    """Month-end values of the three strategies from the end of the warm-up (2014) onwards.

    Columns are ``rl_value``, ``baseline_value`` and ``all_equity_value``; the first row is the lump sum.
    """
    from utils.model_plotting.model_plotting import portfolio_value_history

    comparison = _comparison_module()
    metadata = _read_metadata(Path(model_dir))
    if loader is None:
        baseline = metadata["settings"]["baseline"]
        loader = DataLoader((baseline["us_equities_ticker"], baseline["us_bonds_ticker"]))
    periods = metadata["data_loader_config"]["periods"]
    history = portfolio_value_history(model_dir, (periods["val_year_start"], periods["val_year_end"]), loader)
    equity = comparison.comparison_history(model_dir, loader)["all_equity_value"]
    frame = pd.DataFrame(
        {"rl_value": history["value"], "baseline_value": history["baseline_value"], "all_equity_value": equity}
    )
    return frame.iloc[WARMUP_MONTHS - 1 :]  # from the last warm-up month end (Dec 2014)


def benchmark_prices(frame: pd.DataFrame, loader: DataLoader, equity_ticker: str) -> pd.DataFrame:
    """Price index of the equity ticker on the dates of ``frame``, built from its monthly total returns."""
    data = loader.validation_data(WARMUP_MONTHS)
    returns = pd.concat([data.warmup.frame, data.episode.frame])
    equity_return = returns["equity_price_return"] + returns["equity_dividend_yield"]
    index = (1 + equity_return).cumprod()
    return pd.DataFrame({BENCHMARK: index.reindex(frame.index)})


def summarize(
    frame: pd.DataFrame, prices: pd.DataFrame, inflow_value: float, risk_free: pd.Series | None = None
) -> pd.DataFrame:
    """One column per strategy, one row per statistic from ``compute_portfolio_metrics``."""
    columns = {}
    for column, name in STRATEGIES.items():
        columns[name] = pd.Series(
            compute_portfolio_metrics(
                frame[column],
                prices=prices,
                settings={"benchmark_ticker": BENCHMARK},
                risk_free_history=risk_free,
                inflow_value=inflow_value,
                inflow_frequency="monthly",
                periods_per_year=PERIODS_PER_YEAR,
            )
        )
    return pd.DataFrame(columns).drop(["Benchmark Asset", "Risk-Free Asset"])


def main() -> None:
    metadata = _read_metadata(MODEL_DIR)
    baseline = metadata["settings"]["baseline"]
    loader = DataLoader((baseline["us_equities_ticker"], baseline["us_bonds_ticker"]))
    frame = strategy_values(MODEL_DIR, loader)
    inflow = float(load_settings(SETTINGS_PATH)["inflows"]["value"])
    summary = summarize(
        frame, benchmark_prices(frame, loader, baseline["us_equities_ticker"]), inflow, risk_free_history(frame.index)
    )
    print(f"Period {frame.index[0]:%Y-%m} (lump sum) to {frame.index[-1]:%Y-%m}")
    print(summary.apply(pd.to_numeric).to_string(float_format=lambda x: f"{x:.4f}"))
    print("Ending value:", frame.iloc[-1].round(2).to_dict())


if __name__ == "__main__":
    main()
