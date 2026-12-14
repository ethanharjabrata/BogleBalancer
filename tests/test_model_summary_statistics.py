import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "visualizations"
    / "model_plotting"
    / "2026-12-10_17-02-06"
    / "summary_statistics.py"
)
# The folder name is not a valid module name, so the script is loaded from its path.
_spec = importlib.util.spec_from_file_location("model_summary_statistics", SCRIPT)
script = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(script)


def _frame():
    dates = pd.date_range("2014-12-31", periods=13, freq="ME")
    base = np.linspace(10_000.0, 22_000.0, 13) * (1 + 0.02 * np.sin(np.arange(13)))
    return pd.DataFrame(
        {"rl_value": base * 1.02, "baseline_value": base, "all_equity_value": base * 1.03}, index=dates
    )


def _prices(frame):
    return pd.DataFrame({script.BENCHMARK: 100 * (1 + 0.02 * np.cos(np.arange(13))).cumprod()}, index=frame.index)


def test_summary_has_a_column_per_strategy_and_finite_statistics():
    frame = _frame()
    prices = _prices(frame)

    summary = script.summarize(frame, prices, 1000.0)

    assert list(summary.columns) == ["RL agent", "Baseline", "100% equity"]
    assert {"Sharpe Ratio", "Max Drawdown", "Beta", "Annualized Volatility"} <= set(summary.index)
    assert "Benchmark Asset" not in summary.index
    assert np.isfinite(summary.apply(pd.to_numeric).to_numpy()).all()


def test_higher_valued_strategy_has_higher_return():
    frame = _frame()
    prices = _prices(frame)

    summary = script.summarize(frame, prices, 1000.0)
    row = "Annualized IRR (Cash-Flow Adj.)"

    assert summary.loc[row, "100% equity"] > summary.loc[row, "RL agent"] > summary.loc[row, "Baseline"]


def test_benchmark_prices_follow_the_frame_dates(loader):
    frame = pd.DataFrame(index=loader.validation_data(12).episode.dates)

    prices = script.benchmark_prices(frame, loader, "unused")

    assert prices.index.equals(frame.index)
    assert prices[script.BENCHMARK].notna().all()


def test_contributions_do_not_count_as_return():
    dates = pd.date_range("2014-12-31", periods=13, freq="ME")
    # Pure contributions of 1000 on top of a fixed 1% monthly growth: volatility must be ~0.
    values = [10_000.0]
    for _ in range(12):
        values.append(values[-1] * 1.01 + 1000.0)
    history = pd.Series(values, index=dates)

    metrics = script.compute_portfolio_metrics(
        history, inflow_value=1000.0, inflow_frequency="monthly", periods_per_year=12
    )

    assert metrics["Annualized Volatility"] == pytest.approx(0.0, abs=1e-9)


def test_risk_free_history_matches_months(monkeypatch):
    index = pd.date_range("2014-12-31", periods=4, freq="ME")
    daily = pd.Series(
        [100.0, 101.0, 102.0, 103.0, 104.0],
        index=pd.to_datetime(["2014-12-30", "2015-01-29", "2015-02-27", "2015-03-30", "2015-04-15"]),
    )
    import yfinance

    monkeypatch.setattr(yfinance, "download", lambda *a, **k: pd.DataFrame({"Close": daily}))

    result = script.risk_free_history(index)

    assert list(result) == [100.0, 101.0, 102.0, 103.0]
    assert result.index.equals(index)
