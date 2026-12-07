"""Controlled access to the market data used by the RL agent."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import yaml

if TYPE_CHECKING:
    from utils.data_loader.sampling import SampledPath

CONFIG_PATH = Path(__file__).with_name("config.yaml")
RETURN_COLUMNS = (
    "equity_price_return",
    "bond_price_return",
    "equity_dividend_yield",
    "bond_dividend_yield",
)
_PERIOD_KEYS = (
    "train_year_start",
    "train_year_end",
    "val_year_start",
    "val_year_end",
    "test_year_start",
    "test_year_end",
)


@dataclass(frozen=True)
class LoaderConfig:
    train_year_start: int
    train_year_end: int
    val_year_start: int
    val_year_end: int
    test_year_start: int
    test_year_end: int
    block_duration: int


def _is_integer(value: Any) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _config_integer(section: dict, section_name: str, key: str) -> int:
    if key not in section:
        raise ValueError(f"Data loader config is missing key '{section_name}.{key}'")
    if not _is_integer(section[key]):
        raise ValueError(f"'{section_name}.{key}' must be an integer, got {section[key]!r}")
    return section[key]


def load_config(path: Path | str = CONFIG_PATH) -> LoaderConfig:
    """Read and validate the data loader YAML."""
    try:
        with Path(path).open(encoding="utf-8") as stream:
            raw = yaml.safe_load(stream)
    except FileNotFoundError as exc:
        raise ValueError(f"Data loader config does not exist: {path}") from exc
    if not isinstance(raw, dict):
        raise ValueError("Data loader config must be a YAML mapping")
    for name in ("periods", "bootstrapping"):
        if not isinstance(raw.get(name), dict):
            raise ValueError(f"Data loader config is missing the '{name}' section")

    years = {key: _config_integer(raw["periods"], "periods", key) for key in _PERIOD_KEYS}
    block_duration = _config_integer(raw["bootstrapping"], "bootstrapping", "block_duration")

    for split in ("train", "val", "test"):
        if years[f"{split}_year_start"] > years[f"{split}_year_end"]:
            raise ValueError(f"The {split} period starts after it ends")
    if not (years["train_year_end"] < years["val_year_start"] and years["val_year_end"] < years["test_year_start"]):
        raise ValueError("Periods must be ordered train, val, test without overlapping")
    training_months = 12 * (years["train_year_end"] - years["train_year_start"] + 1)
    if not 1 <= block_duration <= training_months:
        raise ValueError(
            f"'bootstrapping.block_duration' must be between 1 and the {training_months} training months"
        )
    return LoaderConfig(**years, block_duration=block_duration)


def forward_fill(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a date-sorted copy where gaps take the last earlier value.

    Leading NaNs are left in place for the caller to reject.
    """
    if not isinstance(frame, pd.DataFrame) or not isinstance(frame.index, pd.DatetimeIndex):
        raise ValueError("forward_fill requires a DataFrame with a DatetimeIndex")
    if frame.index.has_duplicates:
        raise ValueError("forward_fill requires unique dates")
    return frame.sort_index().ffill()


def _market_frame(frame: pd.DataFrame, tickers: tuple[str, str], name: str) -> pd.DataFrame:
    """Select the two ticker columns as floats on a timezone-free date index."""
    if not isinstance(frame, pd.DataFrame):
        raise ValueError(f"{name} must be a DataFrame")
    missing = [ticker for ticker in tickers if ticker not in frame.columns]
    if missing:
        raise ValueError(f"{name} is missing ticker columns: {missing}")
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise ValueError(f"{name} must have a DatetimeIndex")
    result = frame.loc[:, list(tickers)].astype(float)
    if result.index.tz is not None:
        result.index = result.index.tz_localize(None)
    return result


def build_monthly_returns(
    prices: pd.DataFrame,
    dividends: pd.DataFrame,
    tickers: tuple[str, str],
    first_year: int,
    last_year: int,
) -> pd.DataFrame:
    """Turn daily raw closes and dividend events into monthly returns.

    ``tickers`` is ``(equity, bond)``. Price levels are forward filled; returns
    and dividends never are.
    """
    tickers = tuple(tickers)
    prices = _market_frame(prices, tickers, "Prices")
    dividends = _market_frame(dividends, tickers, "Dividends")
    if np.isinf(prices.to_numpy()).any() or (prices <= 0).any().any():
        raise ValueError("Prices must be positive and finite")
    if np.isinf(dividends.to_numpy()).any() or (dividends < 0).any().any():
        raise ValueError("Dividends must be non-negative and finite")

    grid = pd.date_range(f"{first_year - 1}-12-31", f"{last_year}-12-31", freq="ME")
    # Without an observation at both ends a truncated history would fill as zero returns.
    for label, month_end in (("first December", grid[0]), ("final month", grid[-1])):
        in_month = (prices.index.year == month_end.year) & (prices.index.month == month_end.month)
        unobserved = [ticker for ticker in tickers if prices.loc[in_month, ticker].isna().all()]
        if unobserved:
            raise ValueError(f"No observed price in the {label} ({month_end:%Y-%m}) for: {unobserved}")

    month_closes = forward_fill(prices).resample("ME").last()
    levels = month_closes.reindex(grid).ffill()
    paid = dividends.fillna(0.0).resample("ME").sum().reindex(grid, fill_value=0.0)
    if levels.isna().any().any():
        raise ValueError("Prices are still missing after forward filling")

    previous = levels.shift(1)
    price_returns = levels / previous - 1
    dividend_yields = paid / previous
    result = pd.concat([price_returns, dividend_yields], axis=1).iloc[1:]
    result.columns = list(RETURN_COLUMNS)
    if not np.isfinite(result.to_numpy()).all():
        raise ValueError("Monthly returns contain missing or infinite values")
    return result


@dataclass(frozen=True, eq=False)
class ReturnData:
    """Month-end dates and a read-only copy of the four return columns."""

    dates: pd.DatetimeIndex
    values: np.ndarray

    def __post_init__(self) -> None:
        dates = pd.DatetimeIndex(self.dates)
        values = np.array(self.values, dtype=float)
        if values.shape != (len(dates), len(RETURN_COLUMNS)):
            raise ValueError(f"values must have shape ({len(dates)}, {len(RETURN_COLUMNS)}), got {values.shape}")
        values.flags.writeable = False
        object.__setattr__(self, "dates", dates)
        object.__setattr__(self, "values", values)

    @property
    def frame(self) -> pd.DataFrame:
        """A fresh DataFrame copy of the data."""
        return pd.DataFrame(self.values.copy(), index=self.dates.copy(), columns=list(RETURN_COLUMNS))


@dataclass(frozen=True, eq=False)
class TrainingData(ReturnData):
    """Returns confined to the training years; the only input the samplers accept."""

    year_start: int
    year_end: int

    def __post_init__(self) -> None:
        super().__post_init__()
        if len(self.dates) == 0:
            raise ValueError("Training data must not be empty")
        outside = (self.dates.year < self.year_start) | (self.dates.year > self.year_end)
        if outside.any():
            raise ValueError(
                f"Training data has dates outside {self.year_start}-{self.year_end}: "
                f"first is {self.dates[outside][0]:%Y-%m}"
            )


@dataclass(frozen=True, eq=False)
class EvaluationData:
    """A held-out split (``episode``) and the months just before it (``warmup``)."""

    warmup: ReturnData
    episode: ReturnData


def _check_tickers(tickers: Any) -> tuple[str, str]:
    if not isinstance(tickers, (tuple, list)) or len(tickers) != 2:
        raise ValueError("tickers must be a pair: (equity_ticker, bond_ticker)")
    if not all(isinstance(ticker, str) and ticker.strip() for ticker in tickers):
        raise ValueError("tickers must be non-empty strings")
    equity, bond = (ticker.strip() for ticker in tickers)
    if equity == bond:
        raise ValueError("The equity and bond tickers must be different")
    return equity, bond


def _download(tickers: tuple[str, str], config: LoaderConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Download raw closes and dividend events, starting a month before training."""
    import yfinance as yf

    raw = yf.download(
        list(tickers),
        start=f"{config.train_year_start - 1}-12-01",
        end=f"{config.test_year_end + 1}-01-01",
        auto_adjust=False,
        actions=True,
        progress=False,
    )
    if raw is None or raw.empty:
        raise ValueError(f"Market-data provider returned no data for {list(tickers)}")
    for field in ("Close", "Dividends"):
        if field not in raw:
            raise ValueError(f"Market data has no {field!r} field")
    return raw["Close"], raw["Dividends"]


class DataLoader:
    """The agent's only route to market data, split into train, val and test."""

    def __init__(
        self,
        tickers: tuple[str, str],
        config_path: Path | str = CONFIG_PATH,
        market_data: pd.DataFrame | None = None,
        dividends: pd.DataFrame | None = None,
    ) -> None:
        """Load ``(equity_ticker, bond_ticker)``.

        ``market_data`` holds daily raw closes and ``dividends`` the dividend
        events, one column per ticker. When ``market_data`` is omitted both are
        downloaded; when it is supplied, omitted ``dividends`` mean none were paid.
        """
        self._tickers = _check_tickers(tickers)
        self._config = load_config(config_path)
        if market_data is None:
            if dividends is not None:
                raise ValueError("dividends can only be supplied together with market_data")
            market_data, dividends = _download(self._tickers, self._config)
        elif dividends is None:
            dividends = pd.DataFrame(0.0, index=market_data.index, columns=list(self._tickers))
        self._returns = build_monthly_returns(
            market_data,
            dividends,
            self._tickers,
            self._config.train_year_start,
            self._config.test_year_end,
        )

    def _rows(self, year_start: int, year_end: int) -> np.ndarray:
        years = self._returns.index.year
        return np.flatnonzero((years >= year_start) & (years <= year_end))

    def _slice(self, start: int, stop: int) -> ReturnData:
        part = self._returns.iloc[start:stop]
        return ReturnData(part.index, part.to_numpy())

    def training_data(self) -> TrainingData:
        config = self._config
        part = self._returns.iloc[self._rows(config.train_year_start, config.train_year_end)]
        return TrainingData(part.index, part.to_numpy(), config.train_year_start, config.train_year_end)

    def _evaluation_data(self, year_start: int, year_end: int, warmup_months: int) -> EvaluationData:
        rows = self._rows(year_start, year_end)
        first, stop = int(rows[0]), int(rows[-1]) + 1
        if not _is_integer(warmup_months) or warmup_months < 0:
            raise ValueError(f"warmup_months must be a non-negative integer, got {warmup_months!r}")
        if warmup_months > first:
            raise ValueError(f"warmup_months={warmup_months} exceeds the {first} months before the split")
        return EvaluationData(
            warmup=self._slice(first - int(warmup_months), first),
            episode=self._slice(first, stop),
        )

    def validation_data(self, warmup_months: int = 0) -> EvaluationData:
        """The whole validation split, plus the ``warmup_months`` before it.

        Warm-up is only for computing state features; never sample or score it.

        Assumes this is only called to evaluate a policy with frozen weights.
        Updating weights on this data, including the warm-up months, leaks
        held-out data into training.
        """
        return self._evaluation_data(self._config.val_year_start, self._config.val_year_end, warmup_months)

    def test_data(self, warmup_months: int = 0) -> EvaluationData:
        """The whole test split, plus the ``warmup_months`` before it.

        Warm-up is only for computing state features; never sample or score it.

        Assumes this is only called to evaluate a policy with frozen weights.
        Updating weights on this data, including the warm-up months, leaks
        held-out data into training.
        """
        return self._evaluation_data(self._config.test_year_start, self._config.test_year_end, warmup_months)

    def bootstrap(self, n_months: int, seed: int | np.random.Generator | None = None) -> SampledPath:
        """A block-bootstrap path drawn from the training data only."""
        from utils.data_loader.sampling import bootstrap_sample

        return bootstrap_sample(self.training_data(), n_months, self._config.block_duration, seed)

    def synthetic(self, n_months: int, seed: int | np.random.Generator | None = None) -> SampledPath:
        """A path of independently resampled training months."""
        from utils.data_loader.sampling import synthetic_sample

        return synthetic_sample(self.training_data(), n_months, seed)
