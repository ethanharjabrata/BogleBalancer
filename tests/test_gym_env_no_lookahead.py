"""The wrapper may only use returns up to the month a step moves into, and only the split's own data."""
import numpy as np
import pandas as pd
import pytest
from test_data_loader import PERIODS, make_loader, make_market
from test_gym_env import random_actions, split_months

from utils.data_loader.data_loader import RETURN_COLUMNS
from utils.portfolio_env.gym_env import BogleBalancerEnv
from utils.portfolio_env.portfolio_env import (
    STATE_FEATURES,
    WARMUP_MONTHS,
    PortfolioEnv,
)

CONTRIBUTION = 1000.0


def trace(env, actions):
    observation, info = env.reset()
    rows = [(observation.copy(), 0.0, info["value"], info["baseline_value"], info["date"])]
    for action in actions:
        observation, reward, _, truncated, info = env.step(action)
        rows.append((observation.copy(), reward, info["value"], info["baseline_value"], info["date"]))
        if truncated:
            break
    return rows


def assert_same(rows_a, rows_b, steps):
    for (obs_a, *rest_a), (obs_b, *rest_b) in zip(rows_a[: steps + 1], rows_b[: steps + 1], strict=True):
        np.testing.assert_array_equal(obs_a, obs_b)
        assert rest_a == rest_b


def subdir(directory, name):
    path = directory / name
    path.mkdir()
    return path


def perturbed_loader(directory, first_changed_day):
    """The same market, except prices and dividends from ``first_changed_day`` on are replaced."""
    prices, dividends = make_market()
    rng = np.random.default_rng(99)
    late = prices.index >= first_changed_day
    shock = np.exp(np.cumsum(rng.normal(0, 0.05, size=(late.sum(), 2)), axis=0))
    prices = prices.copy()
    prices.loc[late] = prices.loc[late].to_numpy() * shock
    dividends = dividends.copy()
    dividends.loc[late] = rng.uniform(0, 3, size=(late.sum(), 2))
    return make_loader(directory, prices, dividends)


@pytest.mark.parametrize("t", [1, 2, 5, 11, 23])
def test_perturbing_later_months_changes_nothing_earlier(tmp_path, t):
    """Rows up to month ``WARMUP + t`` agree, so the first ``t`` steps (values, baseline, dates) must too."""
    val_start = pd.Timestamp(f"{PERIODS['val_year_start']}-01-01")
    changed_from = val_start + pd.DateOffset(months=t)  # months of the episode after the t-th differ
    base = make_loader(subdir(tmp_path, "a"))
    other = perturbed_loader(subdir(tmp_path, "b"), changed_from)
    actions = random_actions(split_months("val"), seed=t)
    rows_a = trace(BogleBalancerEnv(base, "val"), actions)
    rows_b = trace(BogleBalancerEnv(other, "val"), actions)
    assert_same(rows_a, rows_b, t)
    # The perturbation must actually bite later, otherwise the test proves nothing.
    assert any(a[2] != b[2] for a, b in zip(rows_a[t + 1 :], rows_b[t + 1 :], strict=True))


def test_perturbing_the_final_month_only_changes_the_final_step(tmp_path):
    n = split_months("val")
    changed_from = pd.Timestamp(f"{PERIODS['val_year_end']}-12-01")
    base, other = make_loader(subdir(tmp_path, "a")), perturbed_loader(subdir(tmp_path, "b"), changed_from)
    actions = random_actions(n, seed=4)
    rows_a, rows_b = trace(BogleBalancerEnv(base, "val"), actions), trace(BogleBalancerEnv(other, "val"), actions)
    assert_same(rows_a, rows_b, n - 1)
    assert rows_a[n][2] != rows_b[n][2]


def returns_frame(loader, mode):
    data = loader.validation_data(WARMUP_MONTHS) if mode == "val" else loader.test_data(WARMUP_MONTHS)
    return pd.concat([data.warmup.frame, data.episode.frame])


@pytest.mark.parametrize("t", [1, 3, 7, 12, 20])
def test_truncating_the_path_changes_nothing_before_the_end(tmp_path, t):
    """An inner env on the first ``12 + t`` rows matches one on the full path for ``t`` steps."""
    frame = returns_frame(make_loader(tmp_path), "val")
    actions = random_actions(t, seed=t)

    def inner_trace(rows):
        env = PortfolioEnv(rows, pd.DatetimeIndex([rows.index[0] - pd.offsets.MonthEnd(1), *rows.index]), *_settings())
        env.reset()
        out = []
        for action in actions:
            result = env.step(np.array([(action[0] + 1) / 2, float(action[1] > 0)]))
            out.append((result.observation.copy(), result.reward, result.value, result.date))
        return out, env.baseline_values[: WARMUP_MONTHS + t + 1]

    full, full_baseline = inner_trace(frame)
    cut, cut_baseline = inner_trace(frame.iloc[: WARMUP_MONTHS + t])
    for (obs_a, *rest_a), (obs_b, *rest_b) in zip(full, cut, strict=True):
        np.testing.assert_array_equal(obs_a, obs_b)
        assert rest_a == rest_b
    np.testing.assert_array_equal(full_baseline, cut_baseline)


def _settings():
    from strategies.baseline import DRAG_SETTINGS_PATH, SETTINGS_PATH

    return SETTINGS_PATH, DRAG_SETTINGS_PATH


def test_a_shorter_split_gives_the_same_first_year(tmp_path):
    """A loader whose validation split ends a year earlier gives identical first 12 steps (wrapper level)."""
    short_periods = {**PERIODS, "val_year_end": PERIODS["val_year_start"]}
    prices, dividends = make_market()
    short = make_loader(subdir(tmp_path, "short"), prices, dividends, periods=short_periods)
    full = make_loader(subdir(tmp_path, "full"), prices, dividends)
    actions = random_actions(12, seed=2)
    assert_same(trace(BogleBalancerEnv(short, "val"), actions), trace(BogleBalancerEnv(full, "val"), actions), 12)


# Split isolation


def sentinel_loader(directory, boost=1.5):
    """Validation and test months jump by ``boost - 1`` (a +50% price return) every month."""
    prices, dividends = make_market()
    held_out = prices.index.year >= PERIODS["val_year_start"]
    months = (prices.index.year - PERIODS["val_year_start"]) * 12 + prices.index.month
    factor = np.where(held_out, boost ** months.to_numpy(), 1.0)
    prices = prices.mul(factor, axis=0)
    return make_loader(directory, prices, dividends)


@pytest.mark.parametrize("sampler", ["bootstrap", "synthetic"])
def test_training_never_sees_held_out_data(tmp_path, sampler):
    loader = sentinel_loader(tmp_path)
    env = BogleBalancerEnv(loader, "train", episode_months=24, sampler=sampler)
    first, last = PERIODS["train_year_start"], PERIODS["train_year_end"]
    rng = np.random.default_rng(0)
    for seed in range(100):
        env.reset(seed=seed)
        dates = env.source_dates
        assert dates.year.min() >= first and dates.year.max() <= last
        assert np.abs(env._inner._returns[:, :2]).max() < 0.3  # the sentinel is ~0.5
        if seed < 5:  # a few full episodes: nothing extreme reaches the observations or values
            done = False
            while not done:
                observation, _, _, done, info = env.step(rng.uniform(-1, 1, 2).astype(np.float32))
                assert observation[STATE_FEATURES.index("equity_volatility")] < 0.3
                assert info["value"] < 5e5


def test_evaluation_splits_use_only_their_own_years(tmp_path):
    loader = make_loader(tmp_path)
    val, test = BogleBalancerEnv(loader, "val"), BogleBalancerEnv(loader, "test")
    val_dates, test_dates = val._inner.dates, test._inner.dates
    # Warm-up: the 12 months right before the split; episode: the split's years.
    assert val.episode_dates.year.min() == PERIODS["val_year_start"]
    assert val.episode_dates.year.max() == PERIODS["val_year_end"]
    assert val_dates[1] == pd.Timestamp(f"{PERIODS['val_year_start'] - 1}-01-31")
    assert val_dates[WARMUP_MONTHS] == pd.Timestamp(f"{PERIODS['val_year_start'] - 1}-12-31")
    assert val_dates.max() < pd.Timestamp(f"{PERIODS['test_year_start']}-01-01")  # never touches test data
    assert test.episode_dates.year.min() == PERIODS["test_year_start"]
    assert test.episode_dates.year.max() == PERIODS["test_year_end"]
    assert test_dates[1] == pd.Timestamp(f"{PERIODS['test_year_start'] - 1}-01-31")
    assert test_dates.max() <= pd.Timestamp(f"{PERIODS['test_year_end']}-12-31")


def test_evaluation_returns_come_from_the_right_months(tmp_path):
    """Sentinel check on the real returns: the val env holds the +50% months, the test env too, train never."""
    loader = sentinel_loader(tmp_path)
    val, test = BogleBalancerEnv(loader, "val"), BogleBalancerEnv(loader, "test")
    val_returns, test_returns = val._inner._returns[:, 0], test._inner._returns[:, 0]
    assert (val_returns[WARMUP_MONTHS + 1 :] > 0.3).all()  # sentinel months after the first
    assert (test_returns[WARMUP_MONTHS:] > 0.3).all()
    assert len(test_returns) == WARMUP_MONTHS + split_months("test")  # nothing past test_year_end


# Observation content


def test_observation_matches_an_independent_recomputation(tmp_path):
    loader = make_loader(tmp_path)
    env = BogleBalancerEnv(loader, "val")
    returns = returns_frame(loader, "val")[list(RETURN_COLUMNS)].to_numpy()
    observation, _ = env.reset()
    values = list(env._inner._state.values)  # V_0..V_12 (month 12 after its market move)
    months_since = observation[STATE_FEATURES.index("months_since_rebalance")]
    index, peak = 1.0, 1.0
    assert observation.shape == (6,) and observation.dtype == np.float32
    assert observation[STATE_FEATURES.index("drawdown")] == 0.0
    for action in random_actions(split_months("val"), seed=5):
        observation, _, _, truncated, info = env.step(action)
        month = len(values)  # the month this step moved into
        values.append(info["value"])
        index *= values[month] / (values[month - 1] + CONTRIBUTION)
        peak = max(peak, index)
        months_since = 1 if info["rebalanced"] else months_since + 1

        # (V_m + C) x^12 + C x^11 + ... + C x - V_k = 0, with x = 1 + monthly rate.
        roots = np.roots([values[month - 12] + CONTRIBUTION, *([CONTRIBUTION] * 11), -values[month]])
        growth = [root.real for root in roots if abs(root.imag) < 1e-9 and root.real > 0]
        assert len(growth) == 1
        window = returns[month - 12 : month]  # the 12 months ending at the current one
        total = window[:, :2] + window[:, 2:]
        got = dict(zip(STATE_FEATURES, observation.tolist(), strict=True))
        assert got["trailing_irr"] == pytest.approx(growth[0] ** 12 - 1, rel=1e-5)
        assert got["equity_volatility"] == pytest.approx(total[:, 0].std(ddof=1), rel=1e-5)
        assert got["bond_volatility"] == pytest.approx(total[:, 1].std(ddof=1), rel=1e-5)
        assert got["months_since_rebalance"] == months_since
        assert got["drawdown"] == pytest.approx(1 - index / peak, abs=1e-6)
        assert 0.0 <= got["equity_weight"] <= 1.0
        if truncated:
            break


def test_observation_has_no_dates_or_baseline(tmp_path):
    env = BogleBalancerEnv(make_loader(tmp_path), "val")
    observation, info = env.reset()
    assert len(STATE_FEATURES) == 6 == len(observation)
    assert info["baseline_value"] not in observation.tolist()
    assert STATE_FEATURES == (
        "equity_weight", "trailing_irr", "equity_volatility", "bond_volatility", "months_since_rebalance", "drawdown"
    )


