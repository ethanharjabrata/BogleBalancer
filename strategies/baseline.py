"""Two-asset contribution-funded baseline portfolio simulation."""
from __future__ import annotations

import copy
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from utils.drag_funcs.brokerage_fees import calculate_brokerage_fees
from utils.drag_funcs.capital_gains import TaxProfile, calculate_capital_gains_tax
from utils.drag_funcs.dividend_witholding import calculate_dividend_tax

SETTINGS_PATH = Path(__file__).with_name("settings.yaml")
DRAG_SETTINGS_PATH = Path(__file__).parents[1] / "utils" / "drag_funcs" / "settings.yaml"
_FREQUENCIES = {"daily", "monthly", "quarterly", "yearly"}
_WEIGHT_TOLERANCE = 1e-9

@dataclass(frozen=True)
class _Config:
    start_year: int; end_year: int; tickers: tuple[str, str]; weights: np.ndarray
    rebalance_frequency: str; threshold: float; inflow_frequency: str; inflow_value: float; dividend_pay_lag: int

@dataclass(frozen=True)
class Holdings:
    """Position at the last simulated date, with the value history that produced it.

    ``receivable`` is declared but unpaid dividend cash (already counted in the history,
    not yet reinvested). ``last_rebalance`` is the number of calendar months since the last rebalance,
    counting that month and the ``as_of`` month; the initial purchase counts as a rebalance. After a
    12-month warm-up with no later rebalance it is 12. ``lots`` maps each ticker to a copy of its
    remaining FIFO tax lots (``shares``, ``basis``, ``date``), oldest first.
    """
    as_of: pd.Timestamp; shares: pd.Series; values: pd.Series; cash: float; receivable: float; last_rebalance: int; history: pd.Series; lots: dict[str, list[dict[str, Any]]]

    @property
    def total_value(self) -> float:
        """Equals the last value of ``history``."""
        return float(self.cash + self.receivable + self.values.sum())

    @property
    def tradable_weights(self) -> pd.Series:
        """Asset weights over tradable value (cash and shares, excluding receivable), as used by the drift check."""
        return self.values / (self.cash + self.values.sum())

@lru_cache(maxsize=32)
def _read_yaml(resolved: str, mtime_ns: int) -> Any:
    """Parse one YAML file. ``mtime_ns`` is part of the key, so editing the file invalidates the entry."""
    with Path(resolved).open(encoding="utf-8") as stream: return yaml.safe_load(stream)

def load_settings(config_path: Path | str = SETTINGS_PATH) -> dict[str, Any]:
    """Safely read a YAML mapping. Reads are cached per path and modification time; callers get a private copy."""
    try:
        path = Path(config_path).resolve(); result = copy.deepcopy(_read_yaml(str(path), path.stat().st_mtime_ns))
    except FileNotFoundError as exc: raise ValueError(f"Baseline settings file does not exist: {config_path}") from exc
    if not isinstance(result, dict): raise ValueError("Baseline settings must be a YAML mapping")
    return result

def _number(value: Any, name: str, non_negative: bool = False) -> float:
    if isinstance(value, bool): raise ValueError(f"{name} must be numeric")
    try: result = float(value)
    except (TypeError, ValueError) as exc: raise ValueError(f"{name} must be numeric") from exc
    if not np.isfinite(result) or non_negative and result < 0: raise ValueError(f"{name} must be a non-negative finite number" if non_negative else f"{name} must be finite")
    return result

def _frequency(value: Any, name: str) -> str:
    result = value.lower().strip() if isinstance(value, str) else ""
    if result not in _FREQUENCIES: raise ValueError(f"Unsupported {name}: {value!r}; supported values are {sorted(_FREQUENCIES)}")
    return result

def _validate_config(s: dict[str, Any], rebalance_threshold: float | None = None, dividend_pay_lag_days: int | None = None) -> _Config:
    try: timeframe, baseline, inflows = s["timeframe"], s["baseline"], s["inflows"]
    except KeyError as exc: raise ValueError(f"Missing required baseline settings section: {exc.args[0]}") from exc
    if not all(isinstance(x, dict) for x in (timeframe, baseline, inflows)): raise ValueError("timeframe, baseline, and inflows must be mappings")
    start, end = timeframe.get("start_year"), timeframe.get("end_year")
    if isinstance(start, bool) or isinstance(end, bool) or not isinstance(start, int) or not isinstance(end, int) or start > end: raise ValueError("timeframe start_year and end_year must be integers with start_year <= end_year")
    tickers = (baseline.get("us_equities_ticker"), baseline.get("us_bonds_ticker"))
    if not all(isinstance(x, str) and x.strip() for x in tickers): raise ValueError("baseline requires two non-empty ticker strings")
    weights = np.array([_number(baseline.get("us_equities_weight"), "equity weight"), _number(baseline.get("us_bonds_weight"), "bond weight")])
    if np.any(weights < 0) or not np.isclose(weights.sum(), 1, atol=_WEIGHT_TOLERANCE, rtol=0): raise ValueError(f"Baseline weights must be non-negative and sum to 1.0 within {_WEIGHT_TOLERANCE}")
    threshold = baseline.get("rebalance_threshold") if rebalance_threshold is None else rebalance_threshold
    pay_lag = baseline.get("dividend_pay_lag_days", 1) if dividend_pay_lag_days is None else dividend_pay_lag_days
    if isinstance(pay_lag, bool) or not isinstance(pay_lag, int) or pay_lag < 0: raise ValueError("dividend_pay_lag_days must be a non-negative integer")
    return _Config(start, end, (tickers[0].strip(), tickers[1].strip()), weights, _frequency(baseline.get("rebalance_frequency"), "rebalance frequency"), _number(threshold, "rebalance threshold", True), _frequency(inflows.get("frequency"), "inflow frequency"), _number(inflows.get("value"), "inflow value", True), pay_lag)

def _tax_profile(path: Path | str) -> TaxProfile:
    s = load_settings(path).get("us_investor_settings")
    if not isinstance(s, dict): raise ValueError("drag settings require a us_investor_settings mapping")
    if s.get("filing_status") not in {"single", "mfj"}: raise ValueError("us_investor_settings.filing_status must be 'single' or 'mfj'")
    return TaxProfile(s["filing_status"], _number(s.get("ordinary_taxable_income"), "ordinary taxable income", True), _number(s.get("magi"), "MAGI", True), _number(s.get("state_tax_rate"), "state tax rate", True))

def _clean_prices(prices: pd.DataFrame, tickers: tuple[str, str]) -> pd.DataFrame:
    if not isinstance(prices, pd.DataFrame): raise ValueError("Market prices must be provided as a DataFrame")
    if prices.empty: raise ValueError("Market prices must not be empty")
    missing = [ticker for ticker in tickers if ticker not in prices.columns]
    if missing: raise ValueError(f"Market prices must be complete; missing ticker columns: {missing}")
    r = prices.loc[:, list(tickers)].copy()
    try: r.index = pd.to_datetime(r.index).tz_localize(None)
    except (TypeError, ValueError) as exc: raise ValueError("Market price dates must be valid timestamps") from exc
    if r.index.has_duplicates: raise ValueError("Market price dates must be unique")
    r = r.sort_index().ffill()
    try: r = r.astype(float)
    except (TypeError, ValueError) as exc: raise ValueError("Market prices must be numeric") from exc
    missing_tickers = r.columns[r.isna().any()].tolist()
    if missing_tickers: raise ValueError(f"Market prices are still missing for ticker(s): {missing_tickers}")
    if not np.isfinite(r.to_numpy()).all(): raise ValueError("Market prices must be finite")
    if (r <= 0).any().any(): raise ValueError("Market prices must be positive")
    return r

def _clean_dividends(dividends: pd.DataFrame | None, tickers: tuple[str, str]) -> pd.DataFrame:
    if dividends is None: return pd.DataFrame(0., index=pd.DatetimeIndex([]), columns=list(tickers))
    if not isinstance(dividends, pd.DataFrame): raise ValueError("Dividends must be a DataFrame")
    r = dividends.copy().reindex(columns=list(tickers)).fillna(0.); r.index = pd.to_datetime(r.index).tz_localize(None)
    if not np.isfinite(r.to_numpy(float)).all() or (r < 0).any().any(): raise ValueError("Dividends must be non-negative finite values")
    return r.astype(float)

def load_market_data(tickers: tuple[str, str], start_year: int, end_year: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Download both tickers once, using raw closes with separately reinvested dividends.

    Yahoo adjusted closes embed distributions.  Raw closes are deliberately used here
    so that explicitly modelled gross and post-tax dividend reinvestment is not
    double counted. Missing closes are rejected, never filled.
    """
    import yfinance as yf
    raw = yf.download(list(tickers), start=f"{start_year}-01-01", end=f"{end_year + 1}-01-01", auto_adjust=False, actions=True, progress=False)
    if raw.empty: raise ValueError("Market-data provider returned no data")
    def get(name: str) -> pd.DataFrame:
        if name not in raw: raise ValueError(f"Market data has no {name!r} field")
        x = raw[name]; return (x.to_frame(tickers[0]) if isinstance(x, pd.Series) else x).reindex(columns=list(tickers))
    return _clean_prices(get("Close"), tickers), _clean_dividends(get("Dividends"), tickers)

def eligible_dates(index: pd.DatetimeIndex, frequency: str) -> pd.DatetimeIndex:
    """First available trading date per calendar period (or every date for daily)."""
    frequency = _frequency(frequency, "frequency")
    if frequency == "daily": return pd.DatetimeIndex(index)
    keys = index.to_period({"monthly":"M", "quarterly":"Q", "yearly":"Y"}[frequency])
    return pd.DatetimeIndex(index[~keys.duplicated()])

def _buy(shares, cash, prices, proportions, lots, date, net, costs=None):
    """Spend ``cash`` in ``proportions``, updating ``shares`` and ``lots``. Fees are added to ``costs["fees"]`` if given."""
    for i, amount in enumerate(cash * proportions):
        if amount <= 0: continue
        fee = calculate_brokerage_fees({"value": amount, "transaction_type":"purchase"})[3] if net else 0.
        amount = min(amount, cash); qty = max(0., (amount - min(fee, amount)) / prices[i]); shares[i] += qty; cash -= amount
        if costs is not None: costs["fees"] += min(fee, amount)
        if lots is not None and qty: lots[i].append({"shares":qty, "basis":qty * prices[i], "date":date})
    return max(cash, 0.)

def _sell(shares, cash, prices, targets, lots, date, profile, costs=None):
    """Sell down to ``targets`` (FIFO). Fees and capital gains tax are added to ``costs["fees"]`` and ``costs["taxes"]`` if given."""
    for i, excess in enumerate(np.maximum(shares * prices - targets, 0.)):
        qty = min(shares[i], excess / prices[i]); gross = qty * prices[i]
        if qty <= 0: continue
        fee = calculate_brokerage_fees({"value":gross, "transaction_type":"sale"})[3] if profile else 0.; tax = 0.
        if lots is not None:
            left = qty
            while left > 1e-12 and lots[i]:
                lot = lots[i][0]; used = min(left, lot["shares"]); basis = lot["basis"] * used / lot["shares"]; gain = used * prices[i] - basis
                if gain > 0: tax += calculate_capital_gains_tax({"gain":gain, "holding_period_days":(date-lot["date"]).days, "tax_profile":profile})[3]
                lot["shares"] -= used; lot["basis"] -= basis; left -= used
                if lot["shares"] <= 1e-12: lots[i].pop(0)
        shares[i] -= qty; cash += max(0., gross-fee-tax)
        if costs is not None: costs["fees"] += fee; costs["taxes"] += tax
    return cash

def _run(prices: pd.DataFrame, dividends: pd.DataFrame, cfg: _Config, profile: TaxProfile | None, *, snapshot_at: int | None = None) -> tuple[pd.Series, Holdings] | tuple[pd.Series, Holdings, Holdings]:
    """Simulate over ``prices``. Returns ``(history, final_holdings)``.

    With ``snapshot_at``, also returns the holdings at the end of that row: what a run on rows ``0..snapshot_at`` would have ended with.
    """
    if snapshot_at is not None and not 0 <= snapshot_at < len(prices): raise ValueError(f"snapshot_at must be a row of the price data, got {snapshot_at}")
    dates = prices.index; rebalances, inflows = set(eligible_dates(dates, cfg.rebalance_frequency)), set(eligible_dates(dates, cfg.inflow_frequency)); shares = np.zeros(2); cash = 0.; lots = [[], []] if profile else None; history=[]; rebalance_date = dates[0]  # the initial purchase
    pending: dict[int, list[tuple[int, float]]] = {}  # pay-date position -> (asset, post-tax amount)
    tickers = list(cfg.tickers); name = "net_portfolio_value" if profile else "gross_portfolio_value"; snapshot = None

    def holdings_at(position: int, price: np.ndarray) -> Holdings:
        """Copy of the position at the end of row ``position``; later rows cannot change it."""
        as_of = dates[position]
        receivable = sum(amount for payments in pending.values() for _, amount in payments)
        last_rebalance = 12*(as_of.year - rebalance_date.year) + as_of.month - rebalance_date.month + 1
        series = pd.Series(history,index=dates[:position+1],dtype=float,name=name)
        remaining = {ticker: [dict(lot) for lot in lots[i]] if lots is not None else [] for i, ticker in enumerate(tickers)}
        return Holdings(pd.Timestamp(as_of), pd.Series(shares.copy(),index=tickers,dtype=float), pd.Series(shares*price,index=tickers,dtype=float), float(cash), float(receivable), last_rebalance, series, remaining)

    # Plain arrays and a dict: per-row pandas lookups would dominate the run time.
    price_array = np.ascontiguousarray(prices.to_numpy(float))
    dividend_rows = dict(zip(dividends.index, dividends.to_numpy(float)))
    duplicated_dividend_dates = set(dividends.index[dividends.index.duplicated()])
    for position, date in enumerate(dates):
        price = price_array[position]
        # Entitlement is fixed on the ex-date, from the shares held before that day's trades.
        if date in dividend_rows:
            if date in duplicated_dividend_dates: raise ValueError(f"Dividend dates must be unique; {date} appears more than once")
            for i, dividend in enumerate(dividend_rows[date]):
                gross = shares[i]*dividend
                if gross > 0:
                    post = calculate_dividend_tax({"dividend_amount":gross, "is_qualified":True, "is_foreign":False, "foreign_withholding_rate":0., "tax_profile":profile})[1] if profile else gross
                    pending.setdefault(position + cfg.dividend_pay_lag, []).append((i, post))
        for i, amount in pending.pop(position, []):
            qty=amount/price[i]; shares[i]+=qty
            if lots is not None: lots[i].append({"shares":qty,"basis":amount,"date":date})
        if date in inflows: cash = _buy(shares, cash+cfg.inflow_value, price, cfg.weights, lots, date, profile is not None)
        total = cash + float(shares @ price); actual = shares*price/total if total else cfg.weights
        if date in rebalances and np.max(np.abs(actual-cfg.weights)) >= cfg.threshold:
            targets=total*cfg.weights; cash=_sell(shares,cash,price,targets,lots,date,profile); deficits=np.maximum(targets-shares*price,0.)
            if cash > 0 and deficits.sum() > 0: cash=_buy(shares,cash,price,deficits/deficits.sum(),lots,date,profile is not None)
            rebalance_date = date
        # Declared but unpaid dividends are owned (so they count in value) but cannot be traded yet.
        receivable = sum(amount for payments in pending.values() for _, amount in payments)
        history.append(cash+receivable+float(shares@price))
        if position == snapshot_at: snapshot = holdings_at(position, price)
    holdings = holdings_at(len(dates) - 1, price)
    if snapshot is None: return holdings.history, holdings
    return holdings.history, holdings, snapshot

def _prepare(config_path, drag_config_path, rebalance_threshold, market_data, dividends, dividend_pay_lag_days=None):
    cfg = _validate_config(load_settings(config_path), rebalance_threshold, dividend_pay_lag_days); profile = _tax_profile(drag_config_path)
    prices, events = load_market_data(cfg.tickers,cfg.start_year,cfg.end_year) if market_data is None else (_clean_prices(market_data,cfg.tickers),_clean_dividends(dividends,cfg.tickers))
    return cfg, profile, prices, events

def simulate_baseline(config_path: Path | str = SETTINGS_PATH, drag_config_path: Path | str = DRAG_SETTINGS_PATH, *, rebalance_threshold: float | None = None, market_data: pd.DataFrame | None = None, dividends: pd.DataFrame | None = None) -> tuple[pd.Series, pd.Series]:
    """Return independent float-valued gross/net histories indexed by trading date."""
    cfg, profile, prices, events = _prepare(config_path, drag_config_path, rebalance_threshold, market_data, dividends)
    gross, _ = _run(prices,events,cfg,None); net, _ = _run(prices,events,cfg,profile)
    if gross.empty or net.empty or gross.isna().any() or net.isna().any(): raise ValueError("Simulation produced an invalid empty or missing history")
    return gross, net

def _simulate_net_holdings_with_snapshot(config_path: Path | str, drag_config_path: Path | str, *, snapshot_at: int, market_data: pd.DataFrame, dividends: pd.DataFrame | None = None, dividend_pay_lag_days: int | None = None) -> tuple[Holdings, Holdings]:
    """``(holdings at the end of row snapshot_at, holdings at the last date)`` from one net simulation.

    The first equals ``simulate_net_holdings`` on rows ``0..snapshot_at`` alone, because the simulation never looks ahead.
    """
    cfg, profile, prices, events = _prepare(config_path, drag_config_path, None, market_data, dividends, dividend_pay_lag_days)
    _, holdings, snapshot = _run(prices,events,cfg,profile,snapshot_at=snapshot_at)
    if holdings.history.isna().any(): raise ValueError("Simulation produced an invalid missing history")
    return snapshot, holdings

def simulate_net_holdings(config_path: Path | str = SETTINGS_PATH, drag_config_path: Path | str = DRAG_SETTINGS_PATH, *, rebalance_threshold: float | None = None, market_data: pd.DataFrame | None = None, dividends: pd.DataFrame | None = None, dividend_pay_lag_days: int | None = None) -> Holdings:
    """Return the net-of-tax holdings at the last date, using the same inputs and net simulation as ``simulate_baseline``.

    The RL agent's validation and test episodes start from these holdings, taken at the end of warm-up. Accepts the same inputs as
    ``simulate_baseline``; the returned ``history`` is identical to its net history.

    ``dividend_pay_lag_days`` overrides the YAML pay lag (in data rows); ``None`` keeps the YAML value. With an
    override, ``history`` matches ``simulate_baseline`` only if the YAML holds the same lag.
    """
    cfg, profile, prices, events = _prepare(config_path, drag_config_path, rebalance_threshold, market_data, dividends, dividend_pay_lag_days)
    _, holdings = _run(prices,events,cfg,profile)
    if holdings.history.isna().any(): raise ValueError("Simulation produced an invalid missing history")
    return holdings
