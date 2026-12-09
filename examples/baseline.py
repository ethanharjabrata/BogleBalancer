"""Run with: .venv\\Scripts\\python -m examples.baseline"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from strategies.baseline import (
    DRAG_SETTINGS_PATH,
    load_market_data,
    load_settings,
    simulate_baseline,
    simulate_net_holdings,
)
from utils.data_loader.data_loader import RETURN_COLUMNS, DataLoader, EvaluationData
from utils.summary_statistics.calculate_summary import compute_portfolio_metrics

BASELINE_SETTINGS_PATH = Path(__file__).parents[1] / "strategies" / "settings.yaml"
SUMMARY_SETTINGS_PATH = Path(__file__).with_name("settings.yaml")


def load_summary_settings() -> dict:
    with SUMMARY_SETTINGS_PATH.open(encoding="utf-8") as stream:
        return yaml.safe_load(stream) or {}


def monthly_baseline_values(
    data: EvaluationData,
    settings_path: Path | str = BASELINE_SETTINGS_PATH,
    drag_settings_path: Path | str = DRAG_SETTINGS_PATH,
) -> pd.Series:
    """Net baseline on the RL interface's month-end grid, as ``V_k`` (value before month k's contribution).

    ``data`` is the same warm-up + episode the interface uses. Prices and dividends are built exactly as
    ``PortfolioEnv`` does (prices from cumulative price returns starting at 100; dividends = yield x
    previous price) and dividends are reinvested at once (``dividend_pay_lag_days=0``). The index runs
    over month ends 0..n, where month 0 is the month end before the first warm-up row.
    """
    settings = load_settings(settings_path)
    tickers = (settings["baseline"]["us_equities_ticker"], settings["baseline"]["us_bonds_ticker"])
    contribution = float(settings["inflows"]["value"])
    returns = pd.concat([data.warmup.frame, data.episode.frame]).loc[:, list(RETURN_COLUMNS)]
    values = returns.to_numpy(dtype=float)
    dates = (returns.index[:1] - pd.offsets.MonthEnd(1)).append(returns.index)
    prices = 100.0 * np.vstack([np.ones(2), np.cumprod(1 + values[:, :2], axis=0)])
    dividends = np.vstack([np.zeros(2), values[:, 2:] * prices[:-1]])
    holdings = simulate_net_holdings(
        settings_path,
        drag_settings_path,
        market_data=pd.DataFrame(prices, index=dates, columns=list(tickers)),
        dividends=pd.DataFrame(dividends, index=dates, columns=list(tickers)),
        dividend_pay_lag_days=0,
    )
    return (holdings.history - contribution).rename("monthly_net_baseline_value")


def write_monthly_csv(path: Path | str) -> None:
    """Download the real splits and write the monthly baseline series for validation and test."""
    settings = load_settings(BASELINE_SETTINGS_PATH)["baseline"]
    loader = DataLoader((settings["us_equities_ticker"], settings["us_bonds_ticker"]))
    frames = []
    for split, data in (("val", loader.validation_data(12)), ("test", loader.test_data(12))):
        series = monthly_baseline_values(data)
        frames.append(series.rename("value").rename_axis("date").reset_index().assign(split=split))
    pd.concat(frames).to_csv(path, index=False)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", help="also write the monthly baseline values (val and test) to this CSV")
    args = parser.parse_args(argv)
    if args.csv:
        write_monthly_csv(args.csv)
    baseline_settings = load_settings(BASELINE_SETTINGS_PATH)
    summary_settings = load_summary_settings()
    baseline_config = baseline_settings["baseline"]
    inflow_config = baseline_settings["inflows"]
    tickers = (
        baseline_config["us_equities_ticker"],
        baseline_config["us_bonds_ticker"],
    )
    prices, dividends = load_market_data(
        tickers,
        baseline_settings["timeframe"]["start_year"],
        baseline_settings["timeframe"]["end_year"],
    )
    gross, net = simulate_baseline(
        BASELINE_SETTINGS_PATH,
        market_data=prices,
        dividends=dividends,
    )
    if gross.empty or net.empty or gross.iloc[-1] < net.iloc[-1]:
        raise RuntimeError("Gross ending value must be greater than or equal to net ending value")
    for label, history in (("Gross / no drag", gross), ("Net / drag-adjusted", net)):
        print(f"\n{label}")
        for metric, value in compute_portfolio_metrics(
            history,
            prices=prices,
            settings=summary_settings,
            inflow_value=inflow_config["value"],
            inflow_frequency=inflow_config["frequency"],
        ).items():
            print(f"{metric}: {value}")
        print(f"Ending value: {history.iloc[-1]:,.2f}")


if __name__ == "__main__":
    main()
