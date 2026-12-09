import math

import pytest
import yaml

from utils.scoring_funcs.scoring_funcs import (
    MIN_GROWTH,
    ScoreState,
    _delta_max_drawdown,
    _log_excess_return,
    running_mdd,
    score,
)


def _state(**overrides):
    values = {"portfolio_value": 10_000.0, "baseline_value": 10_000.0, "index": 1.0, "peak": 1.0,
              "mdd": 0.0, "contribution": 0.0}
    values.update(overrides)
    return ScoreState(**values)


def _config(tmp_path, **overrides):
    values = {"excess_return_weight": 100, "delta_mdd_weight": 1, "wipeout_floor": -25}
    values.update(overrides)
    values = {k: v for k, v in values.items() if v is not None}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(values), encoding="utf-8")
    return path


# _log_excess_return
def test_identical_returns_give_zero():
    prev = _state()
    new = _state(portfolio_value=11_000.0, baseline_value=11_000.0, contribution=1_000.0)
    assert _log_excess_return(prev, new) == 0.0


def test_hand_computed_excess_and_antisymmetry():
    prev = _state(contribution=0.0)
    new = _state(portfolio_value=11_550.0, baseline_value=11_220.0, contribution=1_000.0)
    assert _log_excess_return(prev, new) == pytest.approx(math.log(1.05 / 1.02))
    swapped = _state(portfolio_value=11_220.0, baseline_value=11_550.0, contribution=1_000.0)
    assert _log_excess_return(prev, swapped) == pytest.approx(-math.log(1.05 / 1.02))


def test_asymmetry_clamp_and_validation():
    prev = _state()
    flat = _state(baseline_value=10_000.0)
    assert _log_excess_return(prev, _state(portfolio_value=5_000.0)) == pytest.approx(math.log(0.5))
    assert _log_excess_return(prev, _state(portfolio_value=20_000.0)) == pytest.approx(math.log(2))
    assert _log_excess_return(prev, _state(portfolio_value=0.0)) == pytest.approx(math.log(MIN_GROWTH))
    assert _log_excess_return(prev, flat) == 0.0
    with pytest.raises(ValueError):  # non-positive portfolio denominator
        _log_excess_return(_state(portfolio_value=0.0), _state(portfolio_value=0.0))
    with pytest.raises(ValueError):  # wiped-out baseline (growth underflows to 0)
        _log_excess_return(prev, _state(baseline_value=5e-324))


# _delta_max_drawdown and running_mdd
def test_new_high_has_no_drawdown_change():
    assert _delta_max_drawdown(_state(), _state(index=1.1, peak=1.1)) == 0.0


def test_deeper_drawdown_adds_the_difference():
    assert _delta_max_drawdown(_state(mdd=0.10), _state(index=0.85, peak=1.0, mdd=0.15)) == pytest.approx(0.05)
    assert running_mdd(0.10, 0.85, 1.0) == pytest.approx(0.15)


def test_recovery_never_negative_and_invalid_states_raise():
    assert _delta_max_drawdown(_state(mdd=0.20), _state(index=0.95, peak=1.0, mdd=0.20)) == 0.0
    for bad in ({"peak": 0.5, "index": 1.0}, {"mdd": 1.5}, {"mdd": -0.1}, {"portfolio_value": float("nan")},
                {"baseline_value": 0.0}, {"contribution": -1.0}, {"portfolio_value": float("inf")}):
        with pytest.raises(ValueError):
            _state(**bad)


# score
def test_weights_combine(tmp_path):
    prev = _state(mdd=0.0)
    new = _state(portfolio_value=10_100.0, baseline_value=10_000.0, index=0.95, peak=1.0, mdd=0.05)
    excess = math.log(1.01)
    expected = 100 * excess - 1 * 0.05
    assert score(prev, new, _config(tmp_path)) == pytest.approx(expected)
    assert expected < 100 * excess


def test_weights_are_read_from_file(tmp_path):
    prev = _state()
    new = _state(portfolio_value=10_200.0, index=0.9, peak=1.0, mdd=0.1)
    excess = math.log(1.02)
    assert score(prev, new, _config(tmp_path, excess_return_weight=10)) == pytest.approx(10 * excess - 0.1)
    assert score(prev, new, _config(tmp_path, delta_mdd_weight=0)) == pytest.approx(100 * excess)
    assert score(prev, new, _config(tmp_path, excess_return_weight=0)) == pytest.approx(-0.1)


@pytest.mark.parametrize(
    "overrides",
    [
        {"excess_return_weight": None},
        {"delta_mdd_weight": None},
        {"wipeout_floor": None},
        {"delta_mdd_weight": -1},
        {"excess_return_weight": -1},
        {"excess_return_weight": "100"},
        {"delta_mdd_weight": True},
        {"wipeout_floor": 25},
        {"wipeout_floor": 0},
    ],
)
def test_bad_config_raises(tmp_path, overrides):
    with pytest.raises(ValueError):
        score(_state(), _state(), _config(tmp_path, **overrides))


def test_old_spelling_is_rejected(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("excess_return_weight: 100\ndelta_mdd_weigth: 1\nwipeout_floor: -25\n", encoding="utf-8")
    with pytest.raises(ValueError, match="delta_mdd_weight"):
        score(_state(), _state(), path)


def test_shipped_config_and_neutral_step():
    assert score(_state(), _state(contribution=1_000.0, portfolio_value=11_000.0, baseline_value=11_000.0)) == 0.0


def test_clamps(tmp_path):
    prev = _state()
    wiped = _state(portfolio_value=0.0, index=0.0, mdd=1.0)
    # Loose floor: the numerator clamp alone gives the raw score
    config = _config(tmp_path, wipeout_floor=-1e6, delta_mdd_weight=0)
    assert score(prev, wiped, config) == pytest.approx(100 * math.log(MIN_GROWTH))
    # Tight floor binds
    assert score(prev, wiped, _config(tmp_path, wipeout_floor=-5)) == -5.0
    # Above the floor is returned unchanged
    new = _state(portfolio_value=9_900.0)
    assert score(prev, new, _config(tmp_path, wipeout_floor=-5)) == pytest.approx(100 * math.log(0.99))
