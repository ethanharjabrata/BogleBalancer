from copy import deepcopy

import numpy as np
import pandas as pd
import pytest
import yaml
from scipy.optimize import brentq

from strategies.baseline import simulate_net_holdings
from utils.data_loader.data_loader import RETURN_COLUMNS, EvaluationData, ReturnData
from utils.data_loader.sampling import SampledPath
from utils.portfolio_env import portfolio_env
from utils.portfolio_env.portfolio_env import (
    STATE_FEATURES,
    PortfolioEnv,
    _trailing_irr,
    validate_action,
)

WEIGHT, IRR, EQUITY_VOL, BOND_VOL, MONTHS, DRAWDOWN = range(6)


def _write_settings(path, value=1000, frequency="monthly", pay_lag=1):
    settings = {
        "timeframe": {"start_year": 2000, "end_year": 2020},
        "inflows": {"frequency": frequency, "value": value},
        "baseline": {
            "us_equities_ticker": "AAA", "us_equities_weight": 0.75,
            "us_bonds_ticker": "BBB", "us_bonds_weight": 0.25,
            "dividend_pay_lag_days": pay_lag,
            "rebalance_frequency": "quarterly", "rebalance_threshold": 0.05,
        },
    }
    path.write_text(yaml.safe_dump(settings), encoding="utf-8")
    return path


@pytest.fixture
def settings(tmp_path):
    return _write_settings(tmp_path / "settings.yaml")


def _returns(episode=(), warmup=None, n_episode=3):
    """Zero returns, with the given rows at the start of the warm-up and of the episode."""
    values = np.zeros((12 + max(len(episode), n_episode), 4))
    if warmup is not None:
        values[: len(warmup)] = warmup
    if len(episode):
        values[12 : 12 + len(episode)] = episode
    return values


def _random_returns(n_rows, seed=0):
    rng = np.random.default_rng(seed)
    price = rng.normal([0.008, 0.003], [0.06, 0.02], size=(n_rows, 2))
    dividend = rng.uniform(0, 0.004, size=(n_rows, 2))
    return np.hstack([price, dividend])


def _env(values, settings_path):
    path = SampledPath(
        pd.DataFrame(values, columns=list(RETURN_COLUMNS)),
        pd.DatetimeIndex(["2000-01-31"] * len(values)),
    )
    return PortfolioEnv.from_sample(path, settings_path=settings_path)


def _set_position(env, equity, bond, equity_basis=None):
    """Replace the holdings with the given dollar values, bought last month at price 100."""
    env.reset()
    state = env._state
    date = env._dates[state.month - 1]
    state.prices = np.array([100.0, 100.0])
    state.shares = np.array([equity, bond]) / 100.0
    bases = [equity if equity_basis is None else equity_basis, bond]
    state.lots = [[{"shares": q, "basis": b, "date": date}] for q, b in zip(state.shares, bases)]
    state.cash = state.unpaid = 0.0
    state.values[-1] = float(equity + bond)


def _asset_values(env):
    return env._state.shares * env._state.prices


def _action(target, hold):
    return np.array([target, hold], dtype=float)


def _assert_same_result(a, b):
    np.testing.assert_array_equal(a.observation, b.observation)
    assert (a.done, a.value, a.contribution, a.rebalanced, a.taxes, a.fees, a.date, a.reward) == (
        b.done, b.value, b.contribution, b.rebalanced, b.taxes, b.fees, b.date, b.reward
    )


# --- Action validation ---

@pytest.mark.parametrize(
    ("action", "error"),
    [
        ([0.5, 1], TypeError),
        ((0.5, 1), TypeError),
        (0.5, TypeError),
        (None, TypeError),
        (np.array([True, False]), TypeError),
        (np.array([0.5 + 0j, 1]), TypeError),
        (np.array([0.5, 1], dtype=object), TypeError),
        (np.array(["0.5", "1"]), TypeError),
        (np.array(0.5), ValueError),
        (np.array([0.5]), ValueError),
        (np.array([0.5, 1, 0]), ValueError),
        (np.array([[0.5, 1]]), ValueError),
        (np.array([np.nan, 1]), ValueError),
        (np.array([0.5, np.inf]), ValueError),
        (np.array([-0.01, 1]), ValueError),
        (np.array([1.01, 1]), ValueError),
        (np.array([0.5, 0.5]), ValueError),
        (np.array([0.5, 2]), ValueError),
        (np.array([0.5, -1]), ValueError),
    ],
)
def test_invalid_action_raises_and_changes_nothing(settings, action, error):
    values = _random_returns(16)
    env, untouched = _env(values, settings), _env(values, settings)
    env.reset()
    untouched.reset()
    with pytest.raises(error):
        env.step(action)
    _assert_same_result(env.step(_action(0.4, 0)), untouched.step(_action(0.4, 0)))


@pytest.mark.parametrize(
    ("action", "expected"),
    [
        (np.array([0.0, 1.0]), (0.0, True)),
        (np.array([1.0, 0.0]), (1.0, False)),
        (np.array([1, 0]), (1.0, False)),
        (np.array([0, 1], dtype=np.uint8), (0.0, True)),
        (np.array([0.5, 1], dtype=np.float32), (0.5, True)),
    ],
)
def test_boundary_and_integer_actions_are_accepted(settings, action, expected):
    assert validate_action(action) == expected
    env = _env(_returns(), settings)
    env.reset()
    env.step(action)


# --- Stepping ---

@pytest.mark.parametrize(("hold", "expected"), [(1, [6000, 5000]), (0, [5500, 5500])])
def test_trade_result_with_and_without_hold(settings, hold, expected):
    env = _env(_returns(), settings)
    _set_position(env, 6000, 4000)
    result = env.step(_action(0.5, hold))
    np.testing.assert_allclose(_asset_values(env), expected)
    assert result.rebalanced is (hold == 0)
    assert result.contribution == 1000
    assert result.taxes == 0
    assert result.fees == 0


def test_dividends_are_taxed_held_unpaid_then_invested_toward_target(settings):
    env = _env(_returns(episode=[[0.10, 0.0, 0.01, 0.005]]), settings)
    _set_position(env, 6000, 4000)
    result = env.step(_action(0.5, 1))
    assert env._state.unpaid == pytest.approx(72.25)
    assert result.value == pytest.approx(11672.25)
    assert result.taxes == pytest.approx(12.75)
    assert result.observation[WEIGHT] == pytest.approx(6600 / 11600)

    # Even with hold=1, the dividends and the contribution all go to the underweight bond.
    result = env.step(_action(0.5, 1))
    np.testing.assert_allclose(_asset_values(env), [6600, 5000 + 1000 + 72.25])
    assert env._state.unpaid == 0
    assert env._state.cash == pytest.approx(0)
    assert result.value == pytest.approx(12672.25)


def test_cash_flow_reaching_the_target_is_not_a_rebalance(settings):
    env = _env(_returns(), settings)
    _set_position(env, 5200, 4800)
    before = env._state.months_since_rebalance
    shares = env._state.shares.copy()
    result = env.step(_action(0.5, 0))
    np.testing.assert_allclose(_asset_values(env), [5500, 5500])
    assert (env._state.shares >= shares).all()
    assert result.rebalanced is False
    assert result.observation[MONTHS] == before + 1


def test_rebalance_pays_short_term_capital_gains_tax(settings):
    env = _env(_returns(), settings)
    _set_position(env, 8000, 2000, equity_basis=4000)
    result = env.step(_action(0.5, 0))
    # 2500 of equity is sold, half of it gain: 24% of 1250.
    assert result.taxes == pytest.approx(300)
    assert result.rebalanced is True
    assert result.observation[MONTHS] == 1
    np.testing.assert_allclose(_asset_values(env), [5500, 3000 + 2500 - 300])


def test_hold_never_sells(settings):
    env = _env(_random_returns(132, seed=3), settings)
    env.reset()
    targets = np.random.default_rng(4).uniform(0, 1, size=120)
    for target in targets:
        before = env._state.shares.copy()
        result = env.step(_action(target, 1))
        assert (env._state.shares >= before).all()
        assert result.rebalanced is False
    assert result.done


# --- State and warm-up ---

def test_flat_market_warmup(settings):
    env = _env(_returns(), settings)
    observation = env.reset()
    assert observation.shape == (len(STATE_FEATURES),)
    assert observation.dtype == np.float32
    assert env._state.values[-1] == pytest.approx(12000)
    assert env._state.values[0] == 0
    np.testing.assert_allclose(observation, [0.75, 0, 0, 0, 12, 0], atol=1e-7)


def test_drawdown_is_not_hidden_by_contributions(settings):
    env = _env(_returns(episode=[[-0.05, 0, 0, 0]]), settings)
    env.reset()
    result = env.step(_action(0.75, 1))
    assert result.value == pytest.approx(12512.5)  # above the 12000 before the fall
    assert result.observation[DRAWDOWN] == pytest.approx(487.5 / 13000)


@pytest.mark.parametrize("last_warmup_return", [0.2, -0.2])
def test_drawdown_peak_resets_at_the_episode_start(settings, last_warmup_return):
    warmup = np.zeros((12, 4))
    warmup[3, 0] = -0.5
    warmup[11, 0] = last_warmup_return
    env = _env(_returns(warmup=warmup, episode=[[0.10, 0, 0, 0], [-0.20, 0, 0, 0]]), settings)
    assert env.reset()[DRAWDOWN] == 0
    first = env.step(_action(1.0, 0))
    assert first.observation[DRAWDOWN] == 0
    equity = env._state.shares[0] * env._state.prices[0]
    second = env.step(_action(1.0, 1))
    # The fall is measured from the episode's own peak, with the contribution removed.
    new_equity = _asset_values(env)[0]
    assert new_equity == pytest.approx((equity + 1000) * 0.8, rel=0.01)
    assert second.observation[DRAWDOWN] == pytest.approx(1 - second.value / (first.value + 1000))


def test_loss_in_the_first_episode_month_counts(settings):
    env = _env(_returns(episode=[[-0.10, -0.10, 0, 0]]), settings)
    env.reset()
    assert env.step(_action(0.75, 1)).observation[DRAWDOWN] == pytest.approx(0.10)


def test_irr_and_volatility_match_independent_calculations(settings):
    returns = _random_returns(27, seed=7)
    env = _env(returns, settings)
    env.reset()
    values = list(env._state.values)  # V_0..V_12
    for _ in range(15):
        result = env.step(_action(0.6, 0))
        values.append(result.value)
        month = len(values) - 1
        # (V_m + C) x^12 + C x^11 + ... + C x - V_k = 0, with x = 1 + monthly rate.
        coefficients = [values[month - 12] + 1000, *([1000] * 11), -values[month]]
        roots = np.roots(coefficients)
        growth = [r.real for r in roots if abs(r.imag) < 1e-9 and r.real > 0]
        assert len(growth) == 1
        total = returns[month - 12 : month, :2] + returns[month - 12 : month, 2:]
        assert result.observation[IRR] == pytest.approx(growth[0] ** 12 - 1, rel=1e-5)
        assert result.observation[EQUITY_VOL] == pytest.approx(total[:, 0].std(ddof=1), rel=1e-6)
        assert result.observation[BOND_VOL] == pytest.approx(total[:, 1].std(ddof=1), rel=1e-6)


def test_warmup_matches_the_net_baseline(settings):
    returns = _random_returns(15, seed=11)
    returns[5, 0] = 0.6  # force a rebalance during the warm-up
    env = _env(returns, settings)

    growth = np.vstack([np.ones(2), np.cumprod(1 + returns[:11, :2], axis=0)])
    prices = 100 * growth
    dividends = np.vstack([np.zeros(2), returns[:11, 2:] * prices[:-1]])
    dates = pd.date_range("2000-12-31", periods=12, freq="ME")
    holdings = simulate_net_holdings(
        settings,
        market_data=pd.DataFrame(prices, index=dates, columns=["AAA", "BBB"]),
        dividends=pd.DataFrame(dividends, index=dates, columns=["AAA", "BBB"]),
        dividend_pay_lag_days=0,
    )

    assert holdings.last_rebalance < 12
    assert holdings.receivable == 0
    env.reset()
    np.testing.assert_allclose(env._state.shares, holdings.shares)
    assert env._state.cash == pytest.approx(holdings.cash)
    assert env._state.months_since_rebalance == holdings.last_rebalance
    for i, ticker in enumerate(["AAA", "BBB"]):
        assert env._state.lots[i] == holdings.lots[ticker]
        assert sum(lot["shares"] for lot in holdings.lots[ticker]) == pytest.approx(holdings.shares[ticker])
    np.testing.assert_allclose(env._state.values[:12], [0, *(holdings.history.to_numpy()[1:] - 1000)])


def test_reset_reproduces_the_trajectory(settings):
    env = _env(_random_returns(30, seed=5), settings)
    actions = [_action(target, hold) for target, hold in [(0.2, 0), (0.9, 0), (0.5, 1), (0.1, 0)]]
    first_observation = env.reset()
    first = [env.step(action) for action in actions]
    np.testing.assert_array_equal(env.reset(), first_observation)
    for expected, action in zip(first, actions):
        _assert_same_result(env.step(action), expected)


def test_done_on_the_last_month_and_step_order(settings):
    env = _env(_returns(n_episode=3), settings)
    with pytest.raises(RuntimeError):
        env.step(_action(0.5, 1))
    env.reset()
    assert [env.step(_action(0.5, 1)).done for _ in range(3)] == [False, False, True]
    with pytest.raises(RuntimeError):
        env.step(_action(0.5, 1))


def test_results_do_not_depend_on_later_months(settings):
    returns = _random_returns(24, seed=9)
    changed = returns.copy()
    changed[18:] = _random_returns(6, seed=99)
    env, other = _env(returns, settings), _env(changed, settings)
    np.testing.assert_array_equal(env.reset(), other.reset())
    for _ in range(6):  # months 13..18
        _assert_same_result(env.step(_action(0.3, 0)), other.step(_action(0.3, 0)))


# --- Settings and construction ---

def test_contribution_comes_from_the_settings(tmp_path):
    env = _env(_returns(), _write_settings(tmp_path / "s.yaml", value=250))
    env.reset()
    assert env._state.values[-1] == pytest.approx(3000)
    assert env.step(_action(0.75, 1)).contribution == 250
    assert env._state.values[-1] == pytest.approx(3250)


@pytest.mark.parametrize(
    "overrides",
    [{"frequency": "quarterly"}, {"value": None}, {"value": -1}, {"value": float("inf")}],
)
def test_bad_inflow_settings_raise(tmp_path, overrides):
    path = _write_settings(tmp_path / "s.yaml", **overrides)
    with pytest.raises(ValueError):
        _env(_returns(), path)


def test_evaluation_data_keeps_real_dates(settings):
    dates = pd.date_range("2015-01-31", periods=17, freq="ME")
    values = _random_returns(17, seed=2)
    data = EvaluationData(ReturnData(dates[:12], values[:12]), ReturnData(dates[12:], values[12:]))
    env = PortfolioEnv.from_evaluation(data, settings_path=settings)
    env.reset()
    results = [env.step(_action(0.7, 0)) for _ in range(5)]
    assert [result.date for result in results] == list(dates[12:])
    assert results[-1].done


def test_construction_errors(settings):
    dates = pd.date_range("2015-01-31", periods=14, freq="ME")
    short = EvaluationData(ReturnData(dates[:11], np.zeros((11, 4))), ReturnData(dates[11:], np.zeros((3, 4))))
    empty = EvaluationData(ReturnData(dates[:12], np.zeros((12, 4))), ReturnData(dates[:0], np.zeros((0, 4))))
    with pytest.raises(ValueError):
        PortfolioEnv.from_evaluation(short, settings_path=settings)
    with pytest.raises(ValueError):
        PortfolioEnv.from_evaluation(empty, settings_path=settings)
    with pytest.raises(ValueError):
        _env(np.zeros((12, 4)), settings)
    with pytest.raises(TypeError):
        PortfolioEnv.from_sample(short, settings_path=settings)
    with pytest.raises(TypeError):
        PortfolioEnv.from_evaluation(pd.DataFrame(), settings_path=settings)


# --- Baseline pay-lag override ---

def test_net_holdings_pay_lag_override(tmp_path):
    path = _write_settings(tmp_path / "s.yaml", pay_lag=1)
    dates = pd.date_range("2024-01-31", periods=3, freq="ME")
    prices = pd.DataFrame({"AAA": [100.0] * 3, "BBB": [100.0] * 3}, index=dates)
    dividends = pd.DataFrame({"AAA": [0, 0, 1.0], "BBB": [0.0] * 3}, index=dates)
    data = {"market_data": prices, "dividends": dividends}

    paid = simulate_net_holdings(path, dividend_pay_lag_days=0, **data)
    assert paid.receivable == 0
    assert simulate_net_holdings(path, **data).receivable > 0
    assert simulate_net_holdings(path, dividend_pay_lag_days=None, **data).receivable > 0
    for bad in (-1, 1.5, True, False, "0"):
        with pytest.raises(ValueError, match="dividend_pay_lag_days"):
            simulate_net_holdings(path, dividend_pay_lag_days=bad, **data)


# --- Reward ---

def test_first_step_reward_is_defined_and_zero_for_baseline_like_play(settings):
    env = _env(_returns(), settings)
    env.reset()
    result = env.step(_action(0.75, 0))  # flat market, baseline weights
    assert np.isfinite(result.reward)
    assert result.reward == pytest.approx(0.0, abs=1e-9)

    # In a falling market, an all-equity agent trails the 75/25 baseline.
    losing = _env(_returns(episode=[[-0.10, 0, 0, 0]]), settings)
    losing.reset()
    assert losing.step(_action(1.0, 0)).reward < 0
    # ... and in a rising market it beats it.
    winning = _env(_returns(episode=[[0.10, 0, 0, 0]]), settings)
    winning.reset()
    assert winning.step(_action(1.0, 0)).reward > 0


def test_baseline_series_starts_at_the_agents_warmup_value(settings):
    env = _env(_random_returns(18, seed=3), settings)
    env.reset()
    month = env._state.month
    assert env._baseline_values[month] == pytest.approx(env._state.values[-1])
    assert len(env._baseline_values) == len(env._returns) + 1
    np.testing.assert_allclose(env._baseline_values[: month + 1], env._state.values)
    assert env._state.score_state.baseline_value == env._state.score_state.portfolio_value


def test_running_mdd_is_carried_and_reset(settings):
    env = _env(_random_returns(30, seed=5), settings)
    env.reset()
    assert env._state.mdd == 0.0
    seen, previous, result = 0.0, 0.0, None
    while result is None or not result.done:
        result = env.step(_action(0.9, 0))
        state = env._state
        seen = max(seen, 1 - state.index / state.peak)
        assert state.mdd >= previous
        assert state.mdd == pytest.approx(seen)
        previous = state.mdd
    assert previous > 0
    env.reset()
    assert env._state.mdd == 0.0


# --- Non-copying accessors ---

def test_current_date_and_baseline_value_follow_the_month(settings):
    env = _env(_random_returns(18, seed=3), settings)

    def check():
        assert env.current_date == env.dates[env.month]
        assert env.current_baseline_value == env.baseline_values[env.month]
        assert type(env.current_baseline_value) is float

    check()  # before the first reset
    env.reset()
    check()
    done = False
    while not done:
        done = env.step(_action(0.6, 0)).done
        check()
    env.reset()
    check()


# --- Trailing IRR ---

def _reference_irr(start_value, contribution, end_value):
    """The solve with the objective written out term by term."""
    def surplus(growth):
        return start_value * growth**12 + contribution * sum(growth**j for j in range(1, 13)) - end_value

    upper = 2.0
    while surplus(upper) < 0 and upper < 1e12:
        upper *= 2
    return brentq(surplus, 0.0, upper, xtol=1e-14) ** 12 - 1


@pytest.mark.parametrize(
    ("start_value", "contribution", "end_value"),
    [
        (12_000, 1000, 25_500),
        (12_000, 1000, 24_000),  # flat
        (12_000, 1000, 9_000),  # loss
        (12_000, 1000, 1),  # nearly wiped out
        (12_000, 1000, 500_000),  # large gain
        (0, 1000, 13_000),  # zero start value
        (0, 1000, 4_000),
        (12_000, 0, 15_000),  # zero contribution
        (12_000, 0, 6_000),
        (5_000_000, 1000, 5_100_000),
        (1, 1000, 20_000),
    ],
)
def test_trailing_irr_matches_the_reference_solve(start_value, contribution, end_value):
    expected = _reference_irr(start_value, contribution, end_value)
    assert _trailing_irr(start_value, contribution, end_value) == pytest.approx(expected, rel=0, abs=1e-4)


# --- Lot copying and atomicity ---

def _env_with_a_gain(settings):
    """Equity far above a 50% target with an untaxed gain, so a rebalance sells and edits a lot."""
    env = _env(_returns(), settings)
    _set_position(env, 8000, 2000, equity_basis=4000)
    return env


@pytest.mark.parametrize("hold", [1, 0])
def test_a_failure_after_the_trade_leaves_the_lots_unchanged(settings, monkeypatch, hold):
    env = _env_with_a_gain(settings)
    state = env._state
    lots, shares, values = deepcopy(state.lots), state.shares.copy(), list(state.values)

    def fail(*args):
        raise RuntimeError("scoring failed")

    with monkeypatch.context() as patch:
        patch.setattr(portfolio_env, "score_with", fail)
        with pytest.raises(RuntimeError, match="scoring failed"):
            env.step(_action(0.5, hold))

    assert env._state is state
    assert state.lots == lots
    np.testing.assert_array_equal(state.shares, shares)
    assert state.values == values
    _assert_same_result(env.step(_action(0.5, hold)), _env_with_a_gain(settings).step(_action(0.5, hold)))


@pytest.mark.parametrize("hold", [1, 0])
def test_a_step_does_not_change_the_lots_of_the_previous_state(settings, hold):
    env = _env_with_a_gain(settings)
    previous = env._state
    lots = deepcopy(previous.lots)
    result = env.step(_action(0.5, hold))
    assert result.rebalanced is (hold == 0)  # the rebalance really sells
    assert previous.lots == lots
    assert env._state.lots != lots


def test_reset_after_an_episode_restores_the_original_lots(settings):
    env = _env(_random_returns(48, seed=8), settings)
    env.reset()
    original = deepcopy(env._state.lots)
    results = []
    while not results or not results[-1].done:
        hold = len(results) % 2
        results.append(env.step(_action(0.9 if len(results) % 4 < 2 else 0.2, hold)))
    assert any(result.rebalanced for result in results)
    env.reset()
    assert env._state.lots == original
