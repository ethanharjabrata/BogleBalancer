import pandas as pd
import pytest
import yaml

from strategies.baseline import simulate_baseline


def _write_config(tmp_path, **extra):
    value = {
        "timeframe": {"start_year": 2024, "end_year": 2024},
        "inflows": {"frequency": "yearly", "value": 1000},
        "baseline": {
            "us_equities_ticker": "AAA", "us_equities_weight": 0.75,
            "us_bonds_ticker": "BBB", "us_bonds_weight": 0.25,
            "rebalance_frequency": "yearly", "rebalance_threshold": 0.5,
            **extra,
        },
    }
    path = tmp_path / "settings.yaml"
    path.write_text(yaml.safe_dump(value), encoding="utf-8")
    return path


def _market(aaa_prices, dividend_position):
    dates = pd.bdate_range("2024-01-02", periods=len(aaa_prices))
    prices = pd.DataFrame({"AAA": aaa_prices, "BBB": [100.0] * len(dates)}, index=dates)
    dividends = pd.DataFrame(0.0, index=dates, columns=["AAA", "BBB"])
    dividends.iloc[dividend_position, 0] = 10.0
    return prices, dividends


# 7.5 AAA shares are held, so a 10.00 dividend is 75.00 gross.
@pytest.mark.parametrize(
    "extra, expected_final",
    [
        ({"dividend_pay_lag_days": 0}, 1000 + 75 / 50 * 100),  # reinvest on ex-date at 50
        ({}, 1000 + 75 / 75 * 100),  # default: one trading day later at 75
        ({"dividend_pay_lag_days": 2}, 1000 + 75 / 100 * 100),
    ],
)
def test_dividend_is_reinvested_at_pay_date_price(tmp_path, extra, expected_final):
    prices, dividends = _market([100.0, 50.0, 75.0, 100.0], dividend_position=1)
    gross, _ = simulate_baseline(
        _write_config(tmp_path, **extra), market_data=prices, dividends=dividends
    )
    assert gross.iloc[-1] == pytest.approx(expected_final)


def test_unpaid_dividend_counts_towards_value_between_ex_and_pay_date(tmp_path):
    # The price falls by exactly the dividend on the ex-date, so value is unchanged.
    prices, dividends = _market([100.0, 90.0, 90.0, 90.0], dividend_position=1)
    gross, net = simulate_baseline(
        _write_config(tmp_path, dividend_pay_lag_days=2),
        market_data=prices, dividends=dividends,
    )
    assert gross.tolist() == pytest.approx([1000.0] * 4)
    # Net records the post-tax receivable and keeps it once reinvested.
    assert 925 < net.iloc[1] < 1000
    assert net.iloc[1:].tolist() == pytest.approx([net.iloc[1]] * 3)


def test_dividend_payable_after_last_date_stays_in_final_value(tmp_path):
    prices, dividends = _market([100.0, 100.0, 90.0], dividend_position=2)
    gross, _ = simulate_baseline(
        _write_config(tmp_path), market_data=prices, dividends=dividends
    )
    assert gross.iloc[-1] == pytest.approx(1000.0)


@pytest.mark.parametrize("lag", [-1, 1.5, True, "1"])
def test_invalid_pay_lag_is_rejected(tmp_path, lag):
    with pytest.raises(ValueError, match="dividend_pay_lag_days"):
        simulate_baseline(_write_config(tmp_path, dividend_pay_lag_days=lag))
