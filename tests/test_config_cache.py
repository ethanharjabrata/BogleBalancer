import os
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

from strategies.baseline import load_settings
from utils.data_loader.data_loader import RETURN_COLUMNS
from utils.data_loader.sampling import SampledPath
from utils.drag_funcs import brokerage_fees, capital_gains, dividend_witholding
from utils.portfolio_env import portfolio_env
from utils.scoring_funcs.scoring_funcs import (
    CONFIG_PATH,
    ScoreState,
    _load_weights,
    score,
    score_with,
)

DRAG_MODULES = [
    (brokerage_fees, brokerage_fees.calculate_brokerage_fees, "brokerage_fee_func"),
    (capital_gains, capital_gains.calculate_capital_gains_tax, "capital_gains_func"),
    (dividend_witholding, dividend_witholding.calculate_dividend_tax, "dividend_witholding_func"),
]


@pytest.fixture
def fresh_dispatch():
    """Empty dispatch caches before and after, so nothing leaks between tests."""
    for module, _, _ in DRAG_MODULES:
        module._configured_function.cache_clear()
    yield
    for module, _, _ in DRAG_MODULES:
        module._configured_function.cache_clear()


def test_load_settings_sees_edits_and_returns_private_copies(tmp_path):
    path = tmp_path / "settings.yaml"
    path.write_text(yaml.safe_dump({"inflows": {"value": 1}}), encoding="utf-8")
    first = load_settings(path)
    first["inflows"]["value"] = 999  # mutating a result must not leak into the cache
    assert load_settings(path)["inflows"]["value"] == 1
    path.write_text(yaml.safe_dump({"inflows": {"value": 2, "extra": True}}), encoding="utf-8")
    assert load_settings(path) == {"inflows": {"value": 2, "extra": True}}


def test_score_weights_see_edits(tmp_path):
    path = tmp_path / "config.yaml"
    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    assert _load_weights(path).excess_return == config["excess_return_weight"]
    path.write_text(yaml.safe_dump({**config, "excess_return_weight": 7}), encoding="utf-8")
    assert _load_weights(path).excess_return == 7


@pytest.mark.parametrize(("module", "calculate", "key"), DRAG_MODULES)
def test_drag_settings_are_parsed_once(module, calculate, key, monkeypatch, fresh_dispatch):
    parses = []

    def spy(stream):
        parses.append(1)
        return yaml.safe_load(stream)

    monkeypatch.setattr(module, "yaml", SimpleNamespace(safe_load=spy))
    for _ in range(50):
        calculate({"value": 100.0})  # the other two return early on a zero gain or dividend
    assert len(parses) == 1
    fresh = yaml.safe_load(module.SETTINGS_PATH.read_text(encoding="utf-8"))
    assert module._configured_function() == fresh[key]


@pytest.mark.parametrize(("module", "calculate", "key"), DRAG_MODULES)
def test_clearing_the_drag_cache_makes_an_edit_visible(module, calculate, key, tmp_path, monkeypatch, fresh_dispatch):
    path = tmp_path / "settings.yaml"
    path.write_text(yaml.safe_dump({key: "us_investor"}), encoding="utf-8")
    monkeypatch.setattr(module, "SETTINGS_PATH", path)
    calculate({"value": 100.0})
    path.write_text(yaml.safe_dump({key: "no_such_function"}), encoding="utf-8")
    calculate({"value": 100.0})  # still the cached name
    module._configured_function.cache_clear()
    with pytest.raises(ValueError, match="no_such_function"):
        calculate({"value": 100.0})


def _sampled_env():
    rng = np.random.default_rng(0)
    values = np.hstack([rng.normal(0.005, 0.04, size=(18, 2)), rng.uniform(0, 0.003, size=(18, 2))])
    path = SampledPath(pd.DataFrame(values, columns=list(RETURN_COLUMNS)), pd.DatetimeIndex(["2000-01-31"] * 18))
    return portfolio_env.PortfolioEnv.from_sample(path)


def test_env_keeps_the_weights_it_was_built_with(tmp_path, monkeypatch):
    path = tmp_path / "config.yaml"
    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    monkeypatch.setattr(portfolio_env, "CONFIG_PATH", path)
    env = _sampled_env()
    action = np.array([0.2, 0.0])
    env.reset()
    before = env.step(action).reward
    assert before != 0

    doubled = {**config, "excess_return_weight": 2 * config["excess_return_weight"], "delta_mdd_weight": 2 * config["delta_mdd_weight"]}
    mtime = path.stat().st_mtime_ns
    path.write_text(yaml.safe_dump(doubled), encoding="utf-8")
    os.utime(path, ns=(mtime + 10**9, mtime + 10**9))  # a quick rewrite can keep the same mtime
    env.reset()
    assert env.step(action).reward == before
    rebuilt = _sampled_env()
    rebuilt.reset()
    assert rebuilt.step(action).reward == pytest.approx(2 * before)


@pytest.mark.parametrize("value", [0.0, 5_000.0, 12_000.0, 14_000.0])
def test_score_and_score_with_agree_exactly(value):
    prev = ScoreState(12_000.0, 12_000.0, 1.0, 1.0, 0.0, 0.0)
    new = ScoreState(value, 13_100.0, value / 13_000.0, max(1.0, value / 13_000.0), max(0.0, 1 - value / 13_000.0), 1_000.0)
    assert score_with(prev, new, _load_weights(CONFIG_PATH)) == score(prev, new)
