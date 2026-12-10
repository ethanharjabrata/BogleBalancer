import pandas as pd
import pytest
import yaml

from strategies.baseline import (
    DRAG_SETTINGS_PATH,
    _simulate_net_holdings_with_snapshot,
    simulate_baseline,
    simulate_net_holdings,
)


def _write_config(path, inflow_frequency="yearly", rebalance_threshold=0.01):
    value = {
        "timeframe": {"start_year": 2024, "end_year": 2024},
        "inflows": {"frequency": inflow_frequency, "value": 1000},
        "baseline": {
            "us_equities_ticker": "AAA", "us_equities_weight": .75,
            "us_bonds_ticker": "BBB", "us_bonds_weight": .25,
            "rebalance_frequency": "monthly", "rebalance_threshold": rebalance_threshold,
        },
    }
    path.write_text(yaml.safe_dump(value), encoding="utf-8")
    return path


@pytest.fixture
def prices():
    dates = pd.to_datetime(["2024-01-02", "2024-01-31", "2024-02-01", "2024-02-29", "2024-03-01"])
    return pd.DataFrame({"AAA": [100, 140, 140, 180, 180], "BBB": [100, 100, 100, 100, 100]}, index=dates)


def test_holdings_without_trades_match_contributions(tmp_path, prices):
    path = _write_config(tmp_path / "settings.yaml", inflow_frequency="yearly", rebalance_threshold=99)
    holdings = simulate_net_holdings(path, rebalance_threshold=99, market_data=prices)
    assert holdings.as_of == prices.index[-1]
    # One 1000 contribution split 75/25 at 100: 7.5 AAA and 2.5 BBB shares, never rebalanced.
    assert holdings.shares["AAA"] == pytest.approx(7.5)
    assert holdings.shares["BBB"] == pytest.approx(2.5)
    assert holdings.values["AAA"] == pytest.approx(1350)
    assert holdings.values["BBB"] == pytest.approx(250)
    assert holdings.cash == pytest.approx(0)
    assert holdings.receivable == pytest.approx(0)
    assert holdings.last_rebalance == 3  # initial purchase in January, as of March
    assert holdings.total_value == pytest.approx(1600)


def test_holdings_history_matches_net_simulation(tmp_path, prices):
    path = _write_config(tmp_path / "settings.yaml", inflow_frequency="monthly", rebalance_threshold=0.01)
    dividends = pd.DataFrame({"AAA": [0, 0, 0, 0, 2.0], "BBB": [0] * 5}, index=prices.index)
    _, net = simulate_baseline(path, rebalance_threshold=0.01, market_data=prices, dividends=dividends)
    holdings = simulate_net_holdings(path, rebalance_threshold=0.01, market_data=prices, dividends=dividends)
    pd.testing.assert_series_equal(holdings.history, net)
    assert holdings.total_value == pytest.approx(net.iloc[-1])


def test_unpaid_dividend_is_receivable_and_counted_in_total(tmp_path, prices):
    # Dividend on the last date with a one-row pay lag: it is declared but not yet reinvested.
    path = _write_config(tmp_path / "settings.yaml", inflow_frequency="monthly", rebalance_threshold=0.01)
    dividends = pd.DataFrame({"AAA": [0, 0, 0, 0, 2.0], "BBB": [0] * 5}, index=prices.index)
    holdings = simulate_net_holdings(path, rebalance_threshold=0.01, market_data=prices, dividends=dividends)
    assert holdings.receivable > 0
    assert holdings.total_value == pytest.approx(holdings.history.iloc[-1])
    assert holdings.total_value == pytest.approx(holdings.cash + holdings.receivable + holdings.values.sum())


def test_last_rebalance_and_weights_after_forced_rebalance(tmp_path, prices):
    # Yearly contribution only. Drift on 2024-02-01 (AAA 140) and 2024-03-01 (AAA 180) exceeds 0.01,
    # so the last rebalance is in the final month, after which tradable weights return close to the 75/25 target.
    # Capital-gains tax on the forced sale reduces reinvested cash, so the match is approximate.
    path = _write_config(tmp_path / "settings.yaml", inflow_frequency="yearly", rebalance_threshold=0.01)
    holdings = simulate_net_holdings(path, rebalance_threshold=0.01, market_data=prices)
    assert holdings.last_rebalance == 1
    assert holdings.tradable_weights["AAA"] == pytest.approx(0.75, abs=0.01)
    assert holdings.tradable_weights["BBB"] == pytest.approx(0.25, abs=0.01)
    assert holdings.total_value == pytest.approx(holdings.history.iloc[-1])


@pytest.mark.parametrize(
    ("jump_month", "expected"),
    [(None, 12), (5, 8), (12, 1)],
)
def test_months_since_rebalance_over_twelve_month_warmup(tmp_path, jump_month, expected):
    # Month-end warm-up data. A one-off AAA price jump forces a single rebalance in that month.
    path = _write_config(tmp_path / "settings.yaml", inflow_frequency="yearly", rebalance_threshold=0.01)
    dates = pd.date_range("2024-01-31", periods=12, freq="ME")
    equity = [140 if jump_month and month >= jump_month else 100 for month in range(1, 13)]
    prices = pd.DataFrame({"AAA": equity, "BBB": [100] * 12}, index=dates)
    holdings = simulate_net_holdings(path, market_data=prices)
    assert holdings.last_rebalance == expected


def _assert_identical_holdings(actual, expected):
    assert actual.as_of == expected.as_of
    pd.testing.assert_series_equal(actual.shares, expected.shares, check_exact=True)
    pd.testing.assert_series_equal(actual.values, expected.values, check_exact=True)
    assert actual.cash == expected.cash
    assert actual.receivable == expected.receivable
    assert actual.last_rebalance == expected.last_rebalance
    assert actual.lots == expected.lots
    pd.testing.assert_series_equal(actual.history, expected.history, check_exact=True, check_freq=False)


@pytest.mark.parametrize("pay_lag", [0, 1])
def test_snapshot_equals_a_run_on_the_prefix(tmp_path, pay_lag):
    path = _write_config(tmp_path / "settings.yaml", inflow_frequency="monthly", rebalance_threshold=0.05)
    dates = pd.date_range("2024-01-31", periods=24, freq="ME")
    # A jump in month 6 forces a warm-up rebalance; the fall in month 15 forces trades after the snapshot.
    equity = [100.0] * 5 + [160.0] * 9 + [80.0] * 10
    prices = pd.DataFrame({"AAA": equity, "BBB": [100.0] * 24}, index=dates)
    dividends = pd.DataFrame({"AAA": [0.0] * 24, "BBB": [0.0] * 24}, index=dates)
    dividends.iloc[[2, 11, 17], :] = [1.0, 0.5]  # row 11 is the snapshot row
    data = {"market_data": prices, "dividends": dividends, "dividend_pay_lag_days": pay_lag}

    snapshot, full = _simulate_net_holdings_with_snapshot(path, DRAG_SETTINGS_PATH, snapshot_at=11, **data)
    prefix = simulate_net_holdings(
        path, market_data=prices.iloc[:12], dividends=dividends.iloc[:12], dividend_pay_lag_days=pay_lag
    )

    assert prefix.last_rebalance < 12  # there was a warm-up rebalance
    assert (prefix.receivable > 0) is (pay_lag == 1)
    _assert_identical_holdings(snapshot, prefix)
    _assert_identical_holdings(full, simulate_net_holdings(path, **data))
    assert full.lots != snapshot.lots  # later trades did not leak into the snapshot


@pytest.mark.parametrize("row", [-1, 5])
def test_snapshot_row_must_be_in_the_data(tmp_path, prices, row):
    path = _write_config(tmp_path / "settings.yaml")
    with pytest.raises(ValueError, match="snapshot_at"):
        _simulate_net_holdings_with_snapshot(path, DRAG_SETTINGS_PATH, snapshot_at=row, market_data=prices)


def test_duplicate_dividend_dates_raise(tmp_path, prices):
    path = _write_config(tmp_path / "settings.yaml", inflow_frequency="monthly")
    dividends = pd.DataFrame({"AAA": [2.0, 3.0], "BBB": [0.0, 0.0]}, index=prices.index[[2, 2]])
    with pytest.raises(ValueError, match="unique"):
        simulate_net_holdings(path, market_data=prices, dividends=dividends)


def test_dividend_dates_outside_the_price_index_are_ignored(tmp_path, prices):
    path = _write_config(tmp_path / "settings.yaml", inflow_frequency="monthly")
    outside = pd.to_datetime(["2023-12-29", "2024-02-15", "2024-02-15", "2024-06-03"])  # one is repeated
    dividends = pd.DataFrame({"AAA": [5.0] * 4, "BBB": [5.0] * 4}, index=outside)
    _assert_identical_holdings(
        simulate_net_holdings(path, market_data=prices, dividends=dividends),
        simulate_net_holdings(path, market_data=prices),
    )
