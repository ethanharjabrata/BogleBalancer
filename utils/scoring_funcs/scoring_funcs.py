"""Per-step reward for the RL agent.

reward_t = w_excess * log((1 + IRR_portfolio_t) / (1 + IRR_baseline_t)) - w_mdd * (MDD_t - MDD_{t-1})

Both IRRs are single-month returns that include the month's new cash:
``V_t / (V_{t-1} + contribution) - 1``. The caller carries the running maximum drawdown.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from numbers import Real
from pathlib import Path

import yaml

CONFIG_PATH = Path(__file__).with_name("config.yaml")
MIN_GROWTH = 1e-2  # floor on 1 + IRR_portfolio, so that a wipe-out never reaches log(<= 0)


@dataclass(frozen=True)
class ScoreState:
    """One snapshot of the episode at a month end, after the market move."""

    portfolio_value: float  # V
    baseline_value: float  # B at the same date
    index: float  # contribution-free growth index
    peak: float  # running max of index
    mdd: float  # running maximum drawdown up to and including this state
    contribution: float  # cash that came in during the step that ended in this state

    def __post_init__(self) -> None:
        for name in ("portfolio_value", "baseline_value", "index", "peak", "mdd", "contribution"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number, got {value!r}")
        if self.portfolio_value < 0:
            raise ValueError(f"portfolio_value must be >= 0, got {self.portfolio_value}")
        if self.baseline_value <= 0:
            raise ValueError(f"baseline_value must be > 0, got {self.baseline_value}")
        if self.index < 0:
            raise ValueError(f"index must be >= 0, got {self.index}")
        if self.peak <= 0 or self.peak < self.index:
            raise ValueError(f"peak must be > 0 and >= index, got peak={self.peak}, index={self.index}")
        if not 0 <= self.mdd <= 1:
            raise ValueError(f"mdd must be in [0, 1], got {self.mdd}")
        if self.contribution < 0:
            raise ValueError(f"contribution must be >= 0, got {self.contribution}")


@dataclass(frozen=True)
class _Weights:
    excess_return: float
    delta_mdd: float
    wipeout_floor: float


def running_mdd(prev_mdd: float, index: float, peak: float) -> float:
    """``max(prev_mdd, 1 - index / peak)``: the single definition of the MDD recursion."""
    if peak <= 0:
        raise ValueError(f"peak must be > 0, got {peak}")
    return max(prev_mdd, 1 - index / peak)


def _log_excess_return(prev: ScoreState, new: ScoreState) -> float:
    c = new.contribution
    start_p, start_b = prev.portfolio_value + c, prev.baseline_value + c
    if start_p <= 0:
        raise ValueError(f"The portfolio return is undefined: V_(t-1) + contribution = {start_p}")
    if start_b <= 0:
        raise ValueError(f"The baseline return is undefined: B_(t-1) + contribution = {start_b}")
    growth_p = max(new.portfolio_value / start_p, MIN_GROWTH)
    growth_b = new.baseline_value / start_b
    if growth_b <= 0:
        raise ValueError(f"The baseline was wiped out (growth {growth_b}); the excess return is undefined")
    return math.log(growth_p) - math.log(growth_b)


def _delta_max_drawdown(prev: ScoreState, new: ScoreState) -> float:
    return running_mdd(prev.mdd, new.index, new.peak) - prev.mdd


def _number(config: dict, key: str, path: Path | str) -> float:
    if key not in config:
        raise ValueError(f"{path}: missing key '{key}'")
    value = config[key]
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{path}: '{key}' must be a finite number, got {value!r}")
    return float(value)


def _load_weights(config_path: Path | str) -> _Weights:
    """Read the weights. Cached per path and modification time; ``_Weights`` is frozen."""
    resolved = Path(config_path).resolve()
    return _load_weights_cached(str(resolved), resolved.stat().st_mtime_ns, str(config_path))


@lru_cache(maxsize=32)
def _load_weights_cached(resolved: str, mtime_ns: int, config_path: str) -> _Weights:
    with open(resolved, encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise TypeError(f"{config_path}: expected a mapping of weights")
    weights = _Weights(
        _number(config, "excess_return_weight", config_path),
        _number(config, "delta_mdd_weight", config_path),
        _number(config, "wipeout_floor", config_path),
    )
    if weights.excess_return < 0:
        raise ValueError(f"{config_path}: 'excess_return_weight' must be >= 0, got {weights.excess_return}")
    if weights.delta_mdd < 0:
        raise ValueError(f"{config_path}: 'delta_mdd_weight' must be >= 0, got {weights.delta_mdd}")
    if weights.wipeout_floor >= 0:
        raise ValueError(f"{config_path}: 'wipeout_floor' must be < 0, got {weights.wipeout_floor}")
    return weights


def score(prev: ScoreState, new: ScoreState, config_path: Path | str = CONFIG_PATH) -> float:
    """Reward for the step from ``prev`` to ``new``, floored at ``wipeout_floor``."""
    return score_with(prev, new, _load_weights(config_path))


def score_with(prev: ScoreState, new: ScoreState, weights: _Weights) -> float:
    """``score`` with weights that are already loaded, so nothing touches the file system."""
    raw = weights.excess_return * _log_excess_return(prev, new) - weights.delta_mdd * _delta_max_drawdown(prev, new)
    return float(max(raw, weights.wipeout_floor))
