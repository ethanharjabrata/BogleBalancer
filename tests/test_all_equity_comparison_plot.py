import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_data_loader import PERIODS
from test_model_plotting import trained  # noqa: F401  (``trained`` is a fixture)

from utils.model_plotting.model_plotting import portfolio_value_history
from utils.portfolio_env.portfolio_env import WARMUP_MONTHS, PortfolioEnv

SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "visualizations"
    / "model_plotting"
    / "2026-12-10_17-02-06"
    / "plot_all_equity_comparison.py"
)
# The folder name is not a valid module name, so the script is loaded from its path.
_spec = importlib.util.spec_from_file_location("plot_all_equity_comparison", SCRIPT)
script = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(script)

VAL_YEARS = (PERIODS["val_year_start"], PERIODS["val_year_end"])


def test_history_shares_the_warmup_and_matches_the_agent(trained, loader):  # noqa: F811
    frame = script.comparison_history(trained.path, loader)
    agent = portfolio_value_history(trained.path, VAL_YEARS, loader)

    assert list(frame.columns) == ["agent_value", "all_equity_value", "phase"]
    pd.testing.assert_index_equal(frame.index, agent.index)
    np.testing.assert_array_equal(frame["agent_value"], agent["value"])
    warmup = frame.iloc[:WARMUP_MONTHS]
    np.testing.assert_array_equal(warmup["all_equity_value"], agent["baseline_value"].iloc[:WARMUP_MONTHS])
    assert np.isfinite(frame["all_equity_value"]).all()


def test_all_new_cash_buys_equity_and_nothing_is_sold(loader):
    env = PortfolioEnv.from_evaluation(loader.validation_data(WARMUP_MONTHS))
    env.reset()
    equity, bonds = env._state.shares.copy()
    assert bonds > 0  # the warm-up bought some, and they must be kept

    done = False
    while not done:
        result = env.step(script.ALL_EQUITY_ACTION)
        shares = env._state.shares
        assert shares[1] == bonds  # no bonds bought or sold
        assert shares[0] > equity  # the contribution and dividends went into equity
        assert env._state.cash == pytest.approx(0, abs=1e-6)
        assert not result.rebalanced
        equity, done = shares[0], result.done


def test_all_equity_values_cover_the_episode(loader):
    env = PortfolioEnv.from_evaluation(loader.validation_data(WARMUP_MONTHS))
    values = script.all_equity_values(env)

    first, last = VAL_YEARS
    assert list(values.index) == list(pd.date_range(f"{first}-01-31", f"{last}-12-31", freq="ME"))
    assert (values > 0).all()


def test_plot_writes_png(tmp_path):
    frame = pd.DataFrame(
        {
            "agent_value": [1000.0, 2000.0, 3100.0, 4200.0],
            "all_equity_value": [1000.0, 2000.0, 3200.0, 4400.0],
            "phase": ["warmup", "warmup", "agent", "agent"],
        },
        index=pd.date_range("2014-11-30", periods=4, freq="ME", name="date"),
    )
    output = tmp_path / "nested" / "plot.png"
    script.plot_comparison(frame, output)

    assert output.read_bytes().startswith(b"\x89PNG")
