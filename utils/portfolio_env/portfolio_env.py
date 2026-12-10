"""Monthly portfolio environment: apply the agent's action, step one month, return the next state.

Month numbering: ``V_k`` is the portfolio value at the end of month ``k``, before the next
contribution. Months 1..12 are the warm-up and the episode starts at month 13. Each step also
returns the reward from ``utils.scoring_funcs.scoring_funcs``, which compares the agent with the
net baseline continued from the end of warm-up.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from strategies.baseline import (
    DRAG_SETTINGS_PATH,
    SETTINGS_PATH,
    Holdings,
    _buy,
    _sell,
    _simulate_net_holdings_with_snapshot,
    _tax_profile,
    _validate_config,
    load_settings,
)
from utils.data_loader.data_loader import RETURN_COLUMNS, EvaluationData
from utils.data_loader.sampling import SampledPath
from utils.drag_funcs.dividend_witholding import calculate_dividend_tax
from utils.scoring_funcs.scoring_funcs import (
    CONFIG_PATH,
    ScoreState,
    _load_weights,
    running_mdd,
    score_with,
)

STATE_FEATURES = (
    "equity_weight",
    "trailing_irr",
    "equity_volatility",
    "bond_volatility",
    "months_since_rebalance",
    "drawdown",
)
WARMUP_MONTHS = 12
_START_PRICE = 100.0
_SAMPLE_ANCHOR = "2001-01-31"  # month 1 of a sampled path
_WEIGHT_GAP_TOLERANCE = 1e-9


@dataclass(frozen=True, eq=False)
class StepResult:
    """Outcome of one month. ``value`` is ``V_k`` and ``date`` is the end of that month."""

    observation: np.ndarray
    done: bool
    value: float
    contribution: float
    rebalanced: bool
    taxes: float  # capital gains tax plus dividend tax
    fees: float
    date: pd.Timestamp
    reward: float


@dataclass
class _State:
    month: int
    shares: np.ndarray
    prices: np.ndarray
    cash: float
    unpaid: float  # declared net dividends, invested at the next step
    lots: list[list[dict[str, Any]]]
    months_since_rebalance: int
    values: list[float]  # V_0..V_month
    index: float  # contribution-free growth since the end of warm-up
    peak: float
    mdd: float  # running maximum drawdown of the index
    score_state: ScoreState  # snapshot at the last month end, the ``prev`` of the next score

    def copy(self, *, copy_lots: bool = True) -> _State:
        """Independent copy. With ``copy_lots=False`` the lot lists are new but share the lot dicts."""
        return _State(
            self.month,
            self.shares.copy(),
            self.prices.copy(),
            self.cash,
            self.unpaid,
            [[dict(lot) for lot in asset] if copy_lots else list(asset) for asset in self.lots],
            self.months_since_rebalance,
            list(self.values),
            self.index,
            self.peak,
            self.mdd,
            self.score_state,
        )

    @property
    def value(self) -> float:
        return float(self.shares @ self.prices + self.cash + self.unpaid)


def validate_action(action: np.ndarray) -> tuple[float, bool]:
    """Check an action and return ``(equity_target, hold)``. Nothing is clipped or rounded.

    ``action`` is an ndarray of shape (2,). The first value is a continuous value from 0 to 1:
    the target equity weight (bond weight is 1 minus it). The second value is a binary hold
    label: 1 means hold (no rebalancing), 0 means rebalance. The month's cash flow is invested
    toward the target in both cases.
    """
    if not isinstance(action, np.ndarray):
        raise TypeError(f"action must be a numpy ndarray, got {type(action).__name__}")
    if action.dtype.kind not in "iuf":
        raise TypeError(f"action must have an integer or float dtype, got {action.dtype}")
    if action.shape != (2,):
        raise ValueError(f"action must have shape (2,), got {action.shape}")
    if not np.isfinite(action).all():
        raise ValueError(f"action must be finite, got {action}")
    target, hold = action[0], action[1]
    if not 0 <= target <= 1:
        raise ValueError(f"The equity target must be from 0 to 1, got {target}")
    if hold != 0 and hold != 1:
        raise ValueError(f"The hold label must be exactly 0 or 1, got {hold}")
    return float(target), bool(hold)


def _market_move(
    shares: np.ndarray, prices: np.ndarray, returns: np.ndarray, tax: Callable[[float], tuple[float, float]]
) -> tuple[np.ndarray, float, float]:
    """Move one month. ``returns`` is a row ordered as ``RETURN_COLUMNS``.

    Returns ``(new_prices, net_dividends, dividend_tax)``; dividends are declared on ``shares``.
    """
    net, taxes = 0.0, 0.0
    for gross in shares * prices * returns[2:]:
        if gross > 0:
            post, paid = tax(float(gross))
            net += post
            taxes += paid
    return prices * (1 + returns[:2]), net, taxes


def _trailing_irr(start_value: float, contribution: float, end_value: float) -> float:
    """Annualised IRR over 12 months, with each contribution made at the start of its month."""
    if start_value <= 0 and contribution <= 0:
        raise ValueError("The IRR is undefined: nothing was invested in the trailing window")

    def surplus(growth: float) -> float:  # growth = 1 + monthly rate
        annuity = 0.0  # growth + growth**2 + ... + growth**12, by Horner's rule
        for _ in range(12):
            annuity = (annuity + 1.0) * growth
        return start_value * growth**12 + contribution * annuity - end_value

    upper = 2.0
    while surplus(upper) < 0 and upper < 1e12:
        upper *= 2
    try:
        growth = brentq(surplus, 0.0, upper, xtol=1e-14)
    except (ValueError, RuntimeError) as exc:
        raise ValueError(f"The IRR solver failed for start={start_value}, end={end_value}") from exc
    return float(growth**12 - 1)


class PortfolioEnv:
    """Two-asset (equity, bond) portfolio stepped one month at a time.

    Build it with ``from_sample`` (training) or ``from_evaluation`` (validation and test). The
    first 12 months are a warm-up run with the net baseline strategy; the episode is the rest.
    """

    def __init__(
        self,
        returns: pd.DataFrame,
        dates: pd.DatetimeIndex,
        settings_path: Path | str,
        drag_settings_path: Path | str,
    ) -> None:
        """``returns`` has months 1..n; ``dates`` has the month ends 0..n."""
        if len(returns) <= WARMUP_MONTHS:
            raise ValueError(f"Need at least 1 episode month after the {WARMUP_MONTHS} warm-up months")
        values = returns.loc[:, list(RETURN_COLUMNS)].to_numpy(dtype=float, copy=True)
        if not np.isfinite(values).all() or (values[:, :2] <= -1).any() or (values[:, 2:] < 0).any():
            raise ValueError("Returns must be finite, with price returns above -1 and non-negative yields")
        self._returns = values
        self._dates = pd.DatetimeIndex(dates)
        self._date_list = list(self._dates)  # indexing this does not box a new Timestamp each time

        config = _validate_config(load_settings(settings_path))
        if config.inflow_frequency != "monthly":
            raise ValueError(f"inflows.frequency must be 'monthly', got {config.inflow_frequency!r}")
        self._contribution = config.inflow_value
        self._baseline_weights = config.weights
        self._profile = _tax_profile(drag_settings_path)
        # Loaded once: an edit to the scoring config takes effect when the next env is built.
        self._score_weights = _load_weights(CONFIG_PATH)
        warmup, full_path = self._net_baseline(config.tickers, settings_path, drag_settings_path)
        self._initial = self._warm_up(config.tickers, warmup)
        self._baseline_values = self._baseline_series(full_path)
        self._initial.score_state = ScoreState(
            portfolio_value=self._initial.values[-1],
            baseline_value=self._baseline_values[self._initial.month],
            index=1.0,
            peak=1.0,
            mdd=0.0,
            contribution=0.0,
        )
        self._state: _State | None = None

    @classmethod
    def from_sample(
        cls,
        path: SampledPath,
        settings_path: Path | str = SETTINGS_PATH,
        drag_settings_path: Path | str = DRAG_SETTINGS_PATH,
    ) -> PortfolioEnv:
        """Training episode. Months get consecutive dates from a fixed January."""
        if not isinstance(path, SampledPath):
            raise TypeError(f"from_sample requires a SampledPath, got {type(path).__name__}")
        first = pd.Timestamp(_SAMPLE_ANCHOR) - pd.offsets.MonthEnd(1)
        dates = pd.date_range(first, periods=len(path.returns) + 1, freq="ME")
        return cls(path.returns, dates, settings_path, drag_settings_path)

    @classmethod
    def from_evaluation(
        cls,
        data: EvaluationData,
        settings_path: Path | str = SETTINGS_PATH,
        drag_settings_path: Path | str = DRAG_SETTINGS_PATH,
    ) -> PortfolioEnv:
        """Validation or test episode, on the real dates."""
        if not isinstance(data, EvaluationData):
            raise TypeError(f"from_evaluation requires EvaluationData, got {type(data).__name__}")
        if len(data.warmup.dates) != WARMUP_MONTHS:
            raise ValueError(f"Warm-up must be exactly {WARMUP_MONTHS} months, got {len(data.warmup.dates)}")
        returns = pd.concat([data.warmup.frame, data.episode.frame])
        before = returns.index[:1] - pd.offsets.MonthEnd(1)
        return cls(returns, before.append(returns.index), settings_path, drag_settings_path)

    def _dividend_tax(self, gross: float) -> tuple[float, float]:
        """``(post_tax, tax)``, with the same arguments as the baseline."""
        result = calculate_dividend_tax({
            "dividend_amount": gross,
            "is_qualified": True,
            "is_foreign": False,
            "foreign_withholding_rate": 0.0,
            "tax_profile": self._profile,
        })
        return result[1], result[3]

    def _warm_up(self, tickers: tuple[str, str], holdings: Holdings) -> _State:
        """Take the net baseline's ``holdings`` at month end 11, then apply month 12's market move."""
        prices = self._synthetic_prices(WARMUP_MONTHS)
        values = [0.0, *(holdings.history.to_numpy()[1:] - self._contribution)]
        state = _State(
            month=WARMUP_MONTHS - 1,
            shares=holdings.shares.to_numpy(dtype=float, copy=True),
            prices=prices[WARMUP_MONTHS - 1].copy(),
            cash=holdings.cash,
            unpaid=holdings.receivable,
            lots=[[dict(lot) for lot in holdings.lots[ticker]] for ticker in tickers],
            months_since_rebalance=holdings.last_rebalance,
            values=[float(value) for value in values],
            index=1.0,
            peak=1.0,
            mdd=0.0,
            score_state=None,  # type: ignore[arg-type]  # set once the baseline series exists
        )
        self._move_market(state)
        return state

    def _synthetic_prices(self, rows: int) -> np.ndarray:
        """Prices at month ends 0..rows-1, starting at ``_START_PRICE``."""
        growth = np.cumprod(1 + self._returns[: rows - 1, :2], axis=0)
        return _START_PRICE * np.vstack([np.ones(2), growth])

    def _net_baseline(
        self, tickers: tuple[str, str], settings_path: Path | str, drag_settings_path: Path | str
    ) -> tuple[Holdings, Holdings]:
        """Net baseline over the full path, with the same prices and dividends as the agent.

        Returns the holdings at the last warm-up row (month end 11) and at the end of the path.
        """
        rows = len(self._returns) + 1
        prices = self._synthetic_prices(rows)
        dividends = np.vstack([np.zeros(2), self._returns[: rows - 1, 2:] * prices[:-1]])
        dates = self._dates[:rows]
        return _simulate_net_holdings_with_snapshot(
            settings_path,
            drag_settings_path,
            snapshot_at=WARMUP_MONTHS - 1,
            market_data=pd.DataFrame(prices, index=dates, columns=list(tickers)),
            dividends=pd.DataFrame(dividends, index=dates, columns=list(tickers)),
            dividend_pay_lag_days=0,
        )

    def _baseline_series(self, full_path: Holdings) -> np.ndarray:
        """Baseline value ``B_k`` for k = 0..n, in the agent's convention (before the month's contribution).

        ``full_path`` is the net baseline run over the full path. Up to the end of warm-up it equals the agent. After
        that, ``B_k = (B_(k-1) + c) * growth_k`` with ``growth_k = (history_k - c) / history_(k-1)``, so the
        baseline continues from the agent's end-of-warm-up value, with its own monthly returns.
        """
        history = full_path.history.to_numpy(dtype=float)
        start = self._initial.month
        series = np.array(self._initial.values + [0.0] * (len(history) - len(self._initial.values)))
        for k in range(start + 1, len(history)):
            if history[k - 1] <= 0:
                raise ValueError(f"The baseline value is not positive at month {k - 1}")
            series[k] = (series[k - 1] + self._contribution) * (history[k] - self._contribution) / history[k - 1]
        return series

    def _move_market(self, state: _State) -> float:
        """Advance ``state`` through the next month and return the dividend tax."""
        state.prices, net, taxes = _market_move(
            state.shares, state.prices, self._returns[state.month], self._dividend_tax
        )
        state.unpaid += net
        state.month += 1
        state.values.append(state.value)
        return taxes

    def _trade(self, state: _State, target: float, hold: bool) -> tuple[bool, dict[str, float]]:
        """Invest the cash flow toward the target, then rebalance unless holding."""
        weights = np.array([target, 1 - target])
        date = self._date_list[state.month]
        costs = {"taxes": 0.0, "fees": 0.0}
        state.cash += self._contribution + state.unpaid
        state.unpaid = 0.0

        self._buy_deficits(state, weights, date, costs)

        sold = False
        total = state.cash + float(state.shares @ state.prices)
        if not hold and total > 0:
            gap = np.max(np.abs(state.shares * state.prices / total - weights))
            if gap > _WEIGHT_GAP_TOLERANCE:
                before = state.shares.copy()
                state.cash = _sell(
                    state.shares, state.cash, state.prices, total * weights, state.lots, date, self._profile, costs
                )
                sold = bool((state.shares < before).any())
                # Targets are the pre-sale ones, as in the baseline; costs leave a small shortfall.
                self._buy_deficits(state, weights, date, costs, total)
        return sold, costs

    @staticmethod
    def _buy_deficits(
        state: _State,
        weights: np.ndarray,
        date: pd.Timestamp,
        costs: dict[str, float],
        total: float | None = None,
    ) -> None:
        """Spend cash on the assets below ``total * weights``. Never sells."""
        state.cash = PortfolioEnv._buy_toward(
            state.shares, state.cash, state.prices, weights, state.lots, date, costs, total
        )

    @staticmethod
    def _buy_toward(
        shares: np.ndarray,
        cash: float,
        prices: np.ndarray,
        weights: np.ndarray,
        lots: list[list[dict[str, Any]]] | None,
        date: pd.Timestamp,
        costs: dict[str, float] | None,
        total: float | None = None,
    ) -> float:
        """``_buy_deficits`` on bare values: updates ``shares`` (and ``lots``) and returns the remaining cash."""
        if total is None:
            total = cash + float(shares @ prices)
        deficits = np.maximum(total * weights - shares * prices, 0.0)
        if cash > 0 and deficits.sum() > 0:
            cash = _buy(shares, cash, prices, deficits / deficits.sum(), lots, date, True, costs)
        return cash

    def _observe(self, state: _State) -> np.ndarray:
        equity = state.shares * state.prices
        tradable = state.cash + equity.sum()
        if tradable <= 0:
            raise ValueError("The observation is undefined for an empty portfolio")
        window = self._returns[state.month - WARMUP_MONTHS : state.month]
        volatility = np.std(window[:, :2] + window[:, 2:], axis=0, ddof=1)
        observation = np.array(
            [
                equity[0] / tradable,
                _trailing_irr(state.values[state.month - WARMUP_MONTHS], self._contribution, state.values[-1]),
                volatility[0],
                volatility[1],
                state.months_since_rebalance,
                1 - state.index / state.peak,
            ],
            dtype=np.float32,
        )
        if not np.isfinite(observation).all():
            raise ValueError(f"Observation is not finite: {dict(zip(STATE_FEATURES, observation, strict=True))}")
        return observation

    @property
    def baseline_values(self) -> np.ndarray:
        """Copy of the baseline value ``B_k`` for k = 0..n, in the agent's convention."""
        return self._baseline_values.copy()

    @property
    def dates(self) -> pd.DatetimeIndex:
        """Month ends 0..n."""
        return self._dates.copy()

    @property
    def current_date(self) -> pd.Timestamp:
        """``dates[month]``, without copying the index."""
        return self._date_list[self.month]

    @property
    def current_baseline_value(self) -> float:
        """``baseline_values[month]``, without copying the array."""
        return float(self._baseline_values[self.month])

    @property
    def episode_length(self) -> int:
        """Number of steps in an episode."""
        return len(self._returns) - WARMUP_MONTHS

    @property
    def month(self) -> int:
        """Index of the current month end (before ``reset`` it is the end of warm-up)."""
        return (self._state or self._initial).month

    @property
    def value(self) -> float:
        """Current portfolio value ``V_k``."""
        return (self._state or self._initial).values[-1]

    def post_cashflow_drift(self) -> float:
        """Largest absolute gap between current and baseline target weights after the next cash flow.

        The coming month's contribution and unpaid dividends are invested toward the baseline weights
        on a copy of the holdings (no sale), as in the first half of ``_trade``; this is the drift the
        baseline's own check sees. Uses current information only. ``0.0`` once the data has ended.
        """
        state = self._state or self._initial
        if state.month >= len(self._returns):
            return 0.0
        shares = state.shares.copy()
        cash = self._buy_toward(  # lots=None: buying only appends lots, so the shares and cash are unaffected
            shares,
            state.cash + (self._contribution + state.unpaid),
            state.prices,
            self._baseline_weights,
            None,
            self._date_list[state.month],
            None,
        )
        total = cash + float(shares @ state.prices)
        if total <= 0:
            return 0.0
        return float(np.max(np.abs(shares * state.prices / total - self._baseline_weights)))

    def reset(self) -> np.ndarray:
        """Restore the end-of-warm-up state and return the first observation."""
        self._state = self._initial.copy()
        return self._observe(self._state)

    def step(self, action: np.ndarray) -> StepResult:
        """Trade at the current month end, then move through the next month.

        ``action`` is an ndarray of shape (2,). The first value is a continuous value from 0 to 1:
        the target equity weight (bond weight is 1 minus it). The second value is a binary hold
        label: 1 means hold (no rebalancing), 0 means rebalance. The month's cash flow is invested
        toward the target in both cases.
        """
        target, hold = validate_action(action)
        if self._state is None:
            raise RuntimeError("Call reset() before step()")
        if self._state.month >= len(self._returns):
            raise RuntimeError("The episode is done; call reset()")

        # Work on a copy so that a failure part-way leaves the environment unchanged.
        # ``_sell`` is the only code that mutates an existing lot dict, and it never runs on a hold,
        # so a hold step can share the dicts. If anything else starts mutating them, copy them always.
        state = self._state.copy(copy_lots=not hold)
        rebalanced, costs = self._trade(state, target, hold)
        state.months_since_rebalance = 1 if rebalanced else state.months_since_rebalance + 1

        previous = state.values[-1]
        dividend_tax = self._move_market(state)
        invested = previous + self._contribution
        if invested <= 0:
            raise ValueError("The drawdown is undefined for an empty portfolio")
        state.index *= state.values[-1] / invested
        state.peak = max(state.peak, state.index)
        state.mdd = running_mdd(state.mdd, state.index, state.peak)
        new = ScoreState(
            portfolio_value=state.values[-1],
            baseline_value=float(self._baseline_values[state.month]),
            index=state.index,
            peak=state.peak,
            mdd=state.mdd,
            contribution=self._contribution,
        )
        reward = score_with(state.score_state, new, self._score_weights)
        state.score_state = new

        observation = self._observe(state)
        self._state = state
        return StepResult(
            observation=observation,
            done=state.month >= len(self._returns),
            value=state.values[-1],
            contribution=self._contribution,
            rebalanced=rebalanced,
            taxes=costs["taxes"] + dividend_tax,
            fees=costs["fees"],
            date=self._date_list[state.month],
            reward=reward,
        )
