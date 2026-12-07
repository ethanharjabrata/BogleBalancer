"""Resampled return paths built from training data only."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from utils.data_loader.data_loader import RETURN_COLUMNS, TrainingData


@dataclass(frozen=True, eq=False)
class SampledPath:
    returns: pd.DataFrame  # one row per step, 0..n_months-1
    source_dates: pd.DatetimeIndex  # the historical month each step was copied from


def _check_inputs(training: TrainingData, n_months: int) -> None:
    # Only TrainingData is accepted, so held-out data cannot be sampled by accident.
    if not isinstance(training, TrainingData):
        raise TypeError(f"Sampling requires TrainingData, got {type(training).__name__}")
    if isinstance(n_months, bool) or not isinstance(n_months, (int, np.integer)) or n_months < 1:
        raise ValueError(f"n_months must be a positive integer, got {n_months!r}")


def _path(training: TrainingData, positions: np.ndarray) -> SampledPath:
    """Copy whole rows, keeping every column of a step from the same month."""
    returns = pd.DataFrame(training.values[positions], columns=list(RETURN_COLUMNS))
    return SampledPath(returns, training.dates[positions])


def bootstrap_sample(
    training: TrainingData,
    n_months: int,
    block_duration: int,
    seed: int | np.random.Generator | None = None,
) -> SampledPath:
    """Moving block bootstrap: random runs of consecutive months, without wrap-around."""
    _check_inputs(training, n_months)
    available = len(training.dates)
    if (
        isinstance(block_duration, bool)
        or not isinstance(block_duration, (int, np.integer))
        or not 1 <= block_duration <= available
    ):
        raise ValueError(f"block_duration must be an integer from 1 to {available}, got {block_duration!r}")
    rng = np.random.default_rng(seed)
    n_blocks = -(-n_months // block_duration)
    starts = rng.integers(0, available - block_duration + 1, size=n_blocks)
    positions = (starts[:, None] + np.arange(block_duration)).ravel()[:n_months]
    return _path(training, positions)


def synthetic_sample(
    training: TrainingData,
    n_months: int,
    seed: int | np.random.Generator | None = None,
) -> SampledPath:
    """Resample months independently and uniformly, with replacement."""
    _check_inputs(training, n_months)
    rng = np.random.default_rng(seed)
    return _path(training, rng.integers(0, len(training.dates), size=n_months))
