"""Gymnasium wrapper around ``PortfolioEnv``.

The wrapper adds no market, trading or reward logic. It decodes the policy's action, steps the inner
environment and reports the result in the Gymnasium API. Data only comes from a ``DataLoader``, so the
train/val/test split cannot be bypassed from here.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any, ClassVar, Literal

import gymnasium
import numpy as np
import pandas as pd
from gymnasium import spaces

from strategies.baseline import DRAG_SETTINGS_PATH, SETTINGS_PATH
from utils.data_loader.data_loader import DataLoader
from utils.portfolio_env.portfolio_env import (
    STATE_FEATURES,
    WARMUP_MONTHS,
    PortfolioEnv,
)

DEFAULT_EPISODE_MONTHS = 120
_ACTION_TOLERANCE = 1e-6
_BOUNDS = {  # (low, high) for each state feature; raw values, never clipped to fit
    "equity_weight": (0.0, 1.0),
    "trailing_irr": (-1.0, np.inf),
    "equity_volatility": (0.0, np.inf),
    "bond_volatility": (0.0, np.inf),
    "months_since_rebalance": (0.0, np.inf),
    "drawdown": (0.0, 1.0),
}


def decode_action(action: Any) -> np.ndarray:
    """Turn a policy output in ``[-1, 1]^2`` into the ``(2,)`` float64 action ``PortfolioEnv`` expects.

    ``target = (a[0] + 1) / 2`` and ``hold = 1 if a[1] > 0 else 0``. The target is clipped to [0, 1]
    only to absorb float32 rounding at the edges. A wrong shape, a non-finite value, or a value outside
    ``[-1, 1]`` by more than 1e-6 raises ``ValueError``.
    """
    values = np.asarray(action)
    if values.dtype.kind not in "iuf":
        raise ValueError(f"action must be numeric, got dtype {values.dtype}")
    values = values.astype(np.float64)
    if values.shape != (2,):
        raise ValueError(f"action must have shape (2,), got {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError(f"action must be finite, got {values}")
    if (np.abs(values) > 1 + _ACTION_TOLERANCE).any():
        raise ValueError(f"action must lie in [-1, 1], got {values}")
    target = min(max((values[0] + 1) / 2, 0.0), 1.0)
    return np.array([target, 1.0 if values[1] > 0 else 0.0], dtype=np.float64)


class BogleBalancerEnv(gymnasium.Env):
    """One portfolio episode per ``reset``. Observations are the raw ``STATE_FEATURES`` (float32).

    ``terminated`` is always False and ``truncated`` is True on the last data month: the episode ends
    because data ran out, not because of a terminal state.
    """

    metadata: ClassVar[dict] = {"render_modes": []}

    def __init__(
        self,
        loader: DataLoader,
        mode: Literal["train", "val", "test"] = "train",
        episode_months: int = DEFAULT_EPISODE_MONTHS,
        sampler: Literal["bootstrap", "synthetic"] = "bootstrap",
        settings_path=SETTINGS_PATH,
        drag_settings_path=DRAG_SETTINGS_PATH,
    ) -> None:
        super().__init__()
        if not isinstance(loader, DataLoader):
            raise TypeError(f"loader must be a DataLoader, got {type(loader).__name__}")
        if mode not in ("train", "val", "test"):
            raise ValueError(f"mode must be 'train', 'val' or 'test', got {mode!r}")
        if sampler not in ("bootstrap", "synthetic"):
            raise ValueError(f"sampler must be 'bootstrap' or 'synthetic', got {sampler!r}")
        if isinstance(episode_months, bool) or not isinstance(episode_months, (int, np.integer)) or episode_months < 1:
            raise ValueError(f"episode_months must be a positive integer, got {episode_months!r}")
        if mode != "train" and episode_months != DEFAULT_EPISODE_MONTHS:
            raise ValueError(f"episode_months only applies to mode='train', got mode={mode!r}")
        self._loader = loader
        self._mode = mode
        self._episode_months = int(episode_months)
        self._sampler = sampler
        self._settings_path = settings_path
        self._drag_settings_path = drag_settings_path
        self._inner: PortfolioEnv | None = None
        self._source_dates: pd.DatetimeIndex | None = None
        self._started = False

        low, high = zip(*(_BOUNDS[name] for name in STATE_FEATURES), strict=True)
        self.observation_space = spaces.Box(np.array(low, dtype=np.float32), np.array(high, dtype=np.float32), shape=(len(STATE_FEATURES),), dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)

        if mode != "train":
            data = loader.validation_data(WARMUP_MONTHS) if mode == "val" else loader.test_data(WARMUP_MONTHS)
            self._inner = PortfolioEnv.from_evaluation(data, settings_path, drag_settings_path)

    @property
    def source_dates(self) -> pd.DatetimeIndex | None:
        """Train mode: the historical month each step of the current path (warm-up included) came from."""
        return None if self._source_dates is None else self._source_dates.copy()

    @property
    def episode_dates(self) -> pd.DatetimeIndex | None:
        """Month ends the episode steps move into. ``None`` before the first ``reset`` in train mode."""
        return None if self._inner is None else self._inner.dates[WARMUP_MONTHS + 1 :]

    def _info(self) -> dict[str, Any]:
        inner = self._inner
        return {
            "date": inner.dates[inner.month].date().isoformat(),
            "value": float(inner.value),
            "baseline_value": float(inner.baseline_values[inner.month]),
            "post_cashflow_drift": float(inner.post_cashflow_drift()),
        }

    def reset(self, *, seed: int | None = None, options: dict | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if self._mode == "train":
            path_seed = int(self.np_random.integers(0, 2**31 - 1))
            draw = self._loader.bootstrap if self._sampler == "bootstrap" else self._loader.synthetic
            path = draw(self._episode_months + WARMUP_MONTHS, path_seed)
            self._inner = PortfolioEnv.from_sample(path, self._settings_path, self._drag_settings_path)
            self._source_dates = path.source_dates
        observation = self._inner.reset()
        self._started = True
        return observation, self._info()

    def step(self, action: Any) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if not self._started:
            raise RuntimeError("Call reset() before step()")
        decoded = decode_action(action)
        result = self._inner.step(decoded)
        info = self._info()
        info.update(
            contribution=float(result.contribution),
            rebalanced=bool(result.rebalanced),
            taxes=float(result.taxes),
            fees=float(result.fees),
            target_equity_weight=float(decoded[0]),
            hold=bool(decoded[1]),
        )
        return result.observation, float(result.reward), False, bool(result.done), info


def make_env(loader: DataLoader, mode: Literal["train", "val", "test"] = "train", **kwargs: Any) -> Callable[[], BogleBalancerEnv]:
    """A zero-argument factory for ``make_vec_env`` / ``SubprocVecEnv``, sharing one ``DataLoader``."""
    return lambda: BogleBalancerEnv(loader, mode, **kwargs)
