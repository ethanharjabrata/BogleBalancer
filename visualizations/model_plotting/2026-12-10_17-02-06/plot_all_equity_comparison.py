"""Plot the value of ``models/2026-12-10_17-02-06`` against a 100% equity strategy over its validation period.

Both start from the same baseline warm-up year. After it, the 100% equity strategy sells all the bonds bought
during the warm-up and puts everything, including every later contribution and dividend, into equities.

Run from the repository root with
``.venv/Scripts/python.exe visualizations/model_plotting/2026-12-10_17-02-06/plot_all_equity_comparison.py``.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUTPUT_DIR = Path(__file__).resolve().parent
REPO_ROOT = OUTPUT_DIR.parents[2]
if str(REPO_ROOT) not in sys.path:  # running a file by path does not put the repository on the path
    sys.path.insert(0, str(REPO_ROOT))

from utils.data_loader.data_loader import DataLoader
from utils.model_plotting.model_plotting import _read_metadata, portfolio_value_history
from utils.portfolio_env.portfolio_env import WARMUP_MONTHS, PortfolioEnv

MODEL_DIR = REPO_ROOT / "models" / OUTPUT_DIR.name
# Equity target 1 sends all new cash to equities; hold = 0 rebalances, which sells any bonds held.
ALL_EQUITY_ACTION = np.array([1.0, 0.0])
WARMUP_COLOR = "#8a8a8a"
AGENT_COLOR = "#2a78d6"  # blue, as in the portfolio value plot
ALL_EQUITY_COLOR = "#eb6834"  # orange
TEXT_COLOR = "#52514e"


def all_equity_values(env: PortfolioEnv) -> pd.Series:
    """Month-end values of the 100% equity strategy for every month after the warm-up, indexed by date."""
    env.reset()
    dates, values, done = [], [], False
    while not done:
        result = env.step(ALL_EQUITY_ACTION)
        dates.append(result.date)
        values.append(result.value)
        done = result.done
    return pd.Series(values, index=pd.DatetimeIndex(dates, name="date"))


def comparison_history(model_dir: Path | str = MODEL_DIR, loader: DataLoader | None = None) -> pd.DataFrame:
    """Month-end values of the model and of the 100% equity strategy, warm-up year included.

    The result is indexed by ``date`` and has the columns ``agent_value``, ``all_equity_value`` and ``phase``
    (``"warmup"``, where the two are equal, then ``"agent"``). Without ``loader``, market data for the tickers
    used in training is downloaded. The model folder holds a pickle, so only load folders you trust.
    """
    metadata = _read_metadata(Path(model_dir))
    if loader is None:
        baseline = metadata["settings"]["baseline"]
        loader = DataLoader((baseline["us_equities_ticker"], baseline["us_bonds_ticker"]))
    periods = metadata["data_loader_config"]["periods"]
    agent = portfolio_value_history(model_dir, (periods["val_year_start"], periods["val_year_end"]), loader)

    env = PortfolioEnv.from_evaluation(loader.validation_data(WARMUP_MONTHS))
    all_equity = all_equity_values(env)
    warmup = agent["value"].iloc[:WARMUP_MONTHS]
    return pd.DataFrame(
        {
            "agent_value": agent["value"],
            "all_equity_value": pd.concat([warmup, all_equity]),
            "phase": agent["phase"],
        }
    )


def plot_comparison(frame: pd.DataFrame, output_path: Path | str) -> None:
    """Draw the two value series of :func:`comparison_history` to a PNG."""
    # A bare Figure never opens a window or joins pyplot's global state, so there is nothing to close.
    from matplotlib.figure import Figure
    from matplotlib.ticker import StrMethodFormatter

    warmup = frame[frame["phase"] == "warmup"]
    joined = frame.iloc[len(warmup) - 1 :]  # starts at the last warm-up point, so the lines have no gap

    figure = Figure(figsize=(11, 6), layout="constrained")
    axes = figure.subplots()
    axes.plot(warmup.index, warmup["agent_value"], color=WARMUP_COLOR, linewidth=2, label="Warm-up (baseline)")
    axes.plot(joined.index, joined["agent_value"], color=AGENT_COLOR, linewidth=2, label="Agent")
    # Dashed and drawn second, so the agent's line shows through where the two overlap.
    axes.plot(
        joined.index,
        joined["all_equity_value"],
        color=ALL_EQUITY_COLOR,
        linewidth=2,
        linestyle="--",
        label="100% equity",
    )
    axes.axvline(warmup.index[-1], color=WARMUP_COLOR, linewidth=1, linestyle=":")

    # The higher of the two terminal values is labelled above its point and the lower one below.
    last = frame.iloc[-1]
    agent_on_top = last["agent_value"] >= last["all_equity_value"]
    for column, name, color, on_top in (
        ("agent_value", "Agent", AGENT_COLOR, agent_on_top),
        ("all_equity_value", "100% equity", ALL_EQUITY_COLOR, not agent_on_top),
    ):
        axes.plot(frame.index[-1], last[column], marker="o", markersize=6, color=color)
        axes.annotate(
            f"{name} ${last[column]:,.0f}",
            (frame.index[-1], last[column]),
            xytext=(8, 5 if on_top else -5),
            textcoords="offset points",
            va="bottom" if on_top else "top",
            color=TEXT_COLOR,
            fontsize=9,
        )
    # Room on the right for the terminal value labels.
    span = frame.index[-1] - frame.index[0]
    axes.set_xlim(frame.index[0] - span * 0.02, frame.index[-1] + span * 0.19)

    first_year, last_year = joined.index[1].year, frame.index[-1].year
    figure.suptitle(f"Agent vs 100% equity, validation period {first_year}–{last_year}", fontweight="bold")
    axes.set_title(f"Both start from the {warmup.index[0].year} baseline warm-up", fontsize=10, color=TEXT_COLOR)
    axes.set_ylabel("Portfolio value ($)")
    axes.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    axes.grid(alpha=0.25)
    axes.spines[["top", "right"]].set_visible(False)
    axes.legend(loc="upper left", frameon=False)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    frame = comparison_history()
    agent_months = frame[frame["phase"] == "agent"]
    first, last = agent_months.index[0].year, agent_months.index[-1].year
    output_path = OUTPUT_DIR / f"agent_vs_all_equity_{first}-{last}.png"
    plot_comparison(frame, output_path)
    print(f"Saved plot to {output_path}")
    agent, all_equity = frame[["agent_value", "all_equity_value"]].iloc[-1]
    print(f"Terminal value: agent ${agent:,.2f}, 100% equity ${all_equity:,.2f}, difference ${agent - all_equity:,.2f}")


if __name__ == "__main__":
    main()
