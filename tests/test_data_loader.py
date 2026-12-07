from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
import yfinance as yf

from utils.data_loader.data_loader import (
    RETURN_COLUMNS,
    DataLoader,
    TrainingData,
    build_monthly_returns,
    forward_fill,
    load_config,
)
from utils.data_loader.sampling import bootstrap_sample, synthetic_sample

ROOT = Path(__file__).parents[1]
TICKERS = ("EQ", "BD")
PERIODS = {
    "train_year_start": 2001,
    "train_year_end": 2008,
    "val_year_start": 2009,
    "val_year_end": 2010,
    "test_year_start": 2011,
    "test_year_end": 2013,
}


def write_config(directory, periods=PERIODS, block_duration=6, name="config.yaml"):
    path = directory / name
    value = {"periods": dict(periods), "bootstrapping": {"block_duration": block_duration}}
    path.write_text(yaml.safe_dump(value), encoding="utf-8")
    return path


def make_market(periods=PERIODS, seed=0):
    """Random daily closes and quarterly dividends covering every period."""
    dates = pd.bdate_range(f"{periods['train_year_start'] - 1}-12-01", f"{periods['test_year_end']}-12-31")
    rng = np.random.default_rng(seed)
    steps = rng.normal(0.0003, [0.01, 0.003], size=(len(dates), 2))
    prices = pd.DataFrame(100 * np.exp(steps.cumsum(axis=0)), index=dates, columns=list(TICKERS))
    dividends = pd.DataFrame(0.0, index=dates, columns=list(TICKERS))
    month_starts = dates[~dates.to_period("M").duplicated()]
    dividends.loc[month_starts[month_starts.month % 3 == 0], :] = [0.4, 0.3]
    return prices, dividends


def make_loader(directory, prices=None, dividends=None, **config):
    if prices is None:
        prices, dividends = make_market(config.get("periods", PERIODS))
    return DataLoader(TICKERS, write_config(directory, **config), market_data=prices, dividends=dividends)


def month(frame_or_series, year, number):
    index = frame_or_series.index
    return (index.year == year) & (index.month == number)


def all_outputs(loader, warmup_months=12):
    validation = loader.validation_data(warmup_months)
    test = loader.test_data(warmup_months)
    return [
        loader.training_data().frame,
        validation.warmup.frame,
        validation.episode.frame,
        test.warmup.frame,
        test.episode.frame,
        loader.bootstrap(600, seed=1).returns,
        loader.synthetic(600, seed=1).returns,
    ]


def assert_all_finite(loader):
    for frame in all_outputs(loader):
        assert len(frame) > 0
        assert list(frame.columns) == list(RETURN_COLUMNS)
        assert np.isfinite(frame.to_numpy()).all()


# No NaNs


def test_injected_gaps_never_reach_any_output(tmp_path):
    prices, dividends = make_market()
    rng = np.random.default_rng(3)
    holes = rng.random(prices.shape) < 0.1
    # The first December and final month must stay observed.
    interior = (prices.index >= "2001-01-01") & (prices.index < "2013-12-01")
    prices = prices.mask(holes & interior[:, None])
    for year in (2004, 2009, 2012):  # one wholly missing month in each split
        prices.loc[month(prices, year, 5), :] = np.nan
    dividends = dividends.mask(rng.random(dividends.shape) < 0.1)

    assert_all_finite(make_loader(tmp_path, prices, dividends))


def test_real_data_has_no_gaps():
    """Needs network access; a failed download fails the test."""
    yf.set_tz_cache_location(str(ROOT / ".cache" / "yfinance"))
    loader = DataLoader(("VTSMX", "VBMFX"))
    config = load_config()

    assert_all_finite(loader)
    assert len(loader.training_data().dates) == 12 * (config.train_year_end - config.train_year_start + 1)
    for split, start, end in (
        (loader.validation_data(12), config.val_year_start, config.val_year_end),
        (loader.test_data(12), config.test_year_start, config.test_year_end),
    ):
        assert len(split.warmup.dates) == 12
        assert len(split.episode.dates) == 12 * (end - start + 1)


# Forward fill does not leak


def test_forward_fill_only_uses_earlier_values():
    frame = pd.DataFrame({"a": [np.nan, 1, np.nan, np.nan, 4]}, index=pd.date_range("2020-01-01", periods=5))
    np.testing.assert_array_equal(forward_fill(frame)["a"], [np.nan, 1, 1, 1, 4])


def test_forward_fill_sorts_first_and_leaves_input_unchanged():
    frame = pd.DataFrame({"a": [np.nan, 1.0, 9.0]}, index=pd.to_datetime(["2020-01-02", "2020-01-01", "2020-01-03"]))
    original = frame.copy()

    result = forward_fill(frame)

    pd.testing.assert_frame_equal(frame, original)
    assert result.index.is_monotonic_increasing
    np.testing.assert_array_equal(result["a"], [1, 1, 9])


def test_forward_fill_requires_unique_datetime_index():
    with pytest.raises(ValueError):
        forward_fill(pd.DataFrame({"a": [1.0]}))
    with pytest.raises(ValueError):
        forward_fill(pd.DataFrame({"a": [1.0, 2.0]}, index=pd.to_datetime(["2020-01-01"] * 2)))


def test_later_values_do_not_change_earlier_output():
    prices, dividends = make_market()
    prices.iloc[::7, 0] = np.nan
    cutoff = pd.Timestamp("2006-06-30")
    changed_prices, changed_dividends = prices.copy(), dividends.copy()
    changed_prices.loc[changed_prices.index > cutoff] *= 3
    changed_dividends.loc[changed_dividends.index > cutoff] += 1

    pd.testing.assert_frame_equal(forward_fill(prices).loc[:cutoff], forward_fill(changed_prices).loc[:cutoff])
    before = build_monthly_returns(prices, dividends, TICKERS, 2001, 2013)
    after = build_monthly_returns(changed_prices, changed_dividends, TICKERS, 2001, 2013)
    pd.testing.assert_frame_equal(before.loc[:cutoff], after.loc[:cutoff])


def test_gap_at_end_of_training_is_filled_from_training(tmp_path):
    prices, dividends = make_market()
    prices.loc[month(prices, 2008, 12), "EQ"] = np.nan
    prices.loc[month(prices, 2009, 1), "EQ"] = 10_000.0

    training = make_loader(tmp_path, prices, dividends).training_data().frame

    # December repeats November's level, so its price return is zero.
    assert training["equity_price_return"].iloc[-1] == 0.0


def test_missing_dividend_is_zero_not_repeated():
    prices, dividends = make_market()
    dividends.loc[dividends.index > "2002-03-31"] = np.nan

    result = build_monthly_returns(prices, dividends, TICKERS, 2001, 2013)

    assert result.loc["2002-03-31", "equity_dividend_yield"] > 0
    assert (result.loc["2002-04-30":, ["equity_dividend_yield", "bond_dividend_yield"]] == 0).all().all()


# Return arithmetic and input validation


def test_monthly_returns_arithmetic():
    dates = pd.to_datetime(["2000-12-29", "2001-01-15", "2001-01-31", "2001-12-31"])
    prices = pd.DataFrame({"EQ": [100, 90, 110, 121], "BD": [50, 50, 49, 49]}, index=dates)
    dividends = pd.DataFrame({"EQ": [5, 1, 2, 0], "BD": [0, 0, 0.5, 0]}, index=dates)

    result = build_monthly_returns(prices, dividends, TICKERS, 2001, 2001)

    assert list(result.columns) == list(RETURN_COLUMNS)
    assert result.index.equals(pd.date_range("2001-01-31", "2001-12-31", freq="ME"))
    np.testing.assert_allclose(result.iloc[0], [0.10, -0.02, 0.03, 0.01])
    np.testing.assert_allclose(result.loc["2001-02-28"], [0, 0, 0, 0])
    np.testing.assert_allclose(result.iloc[-1], [0.10, 0, 0, 0])


def with_row(frame, value):
    result = frame.copy()
    result.iloc[50] = value
    return result


@pytest.mark.parametrize(
    "corrupt",
    [
        lambda p, d: (p.drop(columns="BD"), d),
        lambda p, d: (p, d.drop(columns="EQ")),
        lambda p, d: (with_row(p, 0.0), d),
        lambda p, d: (with_row(p, np.inf), d),
        lambda p, d: (p, with_row(d, -1.0)),
        lambda p, d: (p, with_row(d, np.inf)),
        lambda p, d: (p.loc["2001-01-01":], d),  # no first December
        lambda p, d: (p.loc[:"2013-11-30"], d),  # truncated history
    ],
)
def test_bad_market_data_raises(corrupt):
    prices, dividends = corrupt(*make_market())
    with pytest.raises(ValueError):
        build_monthly_returns(prices, dividends, TICKERS, 2001, 2013)


# Val and test are ringfenced


def extreme_holdout_market():
    """Small training moves, +50% a month (and large dividends) in val and test."""
    prices, dividends = make_market()
    held_out = prices.index >= "2009-01-01"
    months = (prices.index.year - 2009) * 12 + prices.index.month
    last_training = prices.loc[~held_out].iloc[-1]
    for ticker in TICKERS:
        prices.loc[held_out, ticker] = last_training[ticker] * 1.5 ** months[held_out]
    paid = held_out & (dividends["EQ"] > 0)
    dividends.loc[paid] = prices.loc[paid] * 0.5
    return prices, dividends


def test_samples_never_contain_held_out_data(tmp_path):
    loader = make_loader(tmp_path, *extreme_holdout_market())
    assert loader.validation_data().episode.frame["equity_price_return"].min() > 0.49

    for seed in range(200):
        for path in (loader.bootstrap(120, seed), loader.synthetic(120, seed)):
            assert np.abs(path.returns.to_numpy()).max() < 0.2
            assert path.source_dates.year.min() >= 2001
            assert path.source_dates.year.max() <= 2008


def test_changing_held_out_prices_does_not_change_samples(tmp_path):
    original = make_loader(tmp_path)
    changed = make_loader(tmp_path, *extreme_holdout_market())

    for method in ("bootstrap", "synthetic"):
        first, second = getattr(original, method)(120, seed=5), getattr(changed, method)(120, seed=5)
        pd.testing.assert_frame_equal(first.returns, second.returns)
        assert first.source_dates.equals(second.source_dates)


def test_samplers_reject_everything_but_training_data(tmp_path):
    loader = make_loader(tmp_path)
    validation, test = loader.validation_data(12), loader.test_data(12)
    rejected = [loader.training_data().frame]
    for split in (validation, test):
        rejected += [split, split.warmup, split.episode]

    for value in rejected:
        with pytest.raises(TypeError):
            bootstrap_sample(value, 12, 6)
        with pytest.raises(TypeError):
            synthetic_sample(value, 12)


@pytest.mark.parametrize("split", ["validation_data", "test_data"])
def test_training_data_rejects_held_out_dates(tmp_path, split):
    loader = make_loader(tmp_path)
    training, held_out = loader.training_data(), getattr(loader, split)().episode
    dates = training.dates.append(held_out.dates[:1])
    values = np.vstack([training.values, held_out.values[:1]])

    with pytest.raises(ValueError):
        TrainingData(dates, values, training.year_start, training.year_end)


def test_empty_training_data_raises():
    with pytest.raises(ValueError):
        TrainingData(pd.DatetimeIndex([]), np.empty((0, 4)), 2001, 2008)


def test_returned_data_cannot_mutate_the_store(tmp_path):
    loader = make_loader(tmp_path)
    training = loader.training_data()
    original = training.frame

    frame = training.frame
    frame.iloc[:, :] = 99.0

    pd.testing.assert_frame_equal(training.frame, original)
    pd.testing.assert_frame_equal(loader.training_data().frame, original)
    with pytest.raises(ValueError):
        training.values[0, 0] = 99.0


@pytest.mark.parametrize(
    "override",
    [
        {"val_year_start": 2008},  # overlaps training
        {"test_year_start": 2010},  # overlaps validation
        {"train_year_start": 2012, "train_year_end": 2013},  # train after val
        {"val_year_start": 2010, "val_year_end": 2009},  # start after end
        {"train_year_start": True},
        {"train_year_end": "2008"},
        {"test_year_end": 2013.0},
    ],
)
def test_invalid_periods_raise(tmp_path, override):
    with pytest.raises(ValueError):
        load_config(write_config(tmp_path, periods={**PERIODS, **override}))


@pytest.mark.parametrize("block_duration", [0, -1, 97, 6.0, True])
def test_invalid_block_duration_raises(tmp_path, block_duration):
    with pytest.raises(ValueError):
        load_config(write_config(tmp_path, block_duration=block_duration))


@pytest.mark.parametrize(
    "content",
    [
        "",
        "periods: {}\nbootstrapping: {block_duration: 6}",
        yaml.safe_dump({"periods": PERIODS}),
        yaml.safe_dump({"periods": PERIODS, "bootstrapping": {}}),
        yaml.safe_dump({"periods": PERIODS, "boostrapping": {"block_duration": 6}}),
    ],
)
def test_missing_config_entries_raise(tmp_path, content):
    path = tmp_path / "config.yaml"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(path)


def test_repository_config_loads():
    assert load_config().block_duration >= 1


# Sampling behaviour


@pytest.mark.parametrize("block_duration, n_months", [(6, 120), (6, 23), (5, 23), (1, 7)])
def test_bootstrap_blocks_are_consecutive_months(tmp_path, block_duration, n_months):
    loader = make_loader(tmp_path, block_duration=block_duration)

    for seed in range(20):
        path = loader.bootstrap(n_months, seed)
        assert len(path.returns) == len(path.source_dates) == n_months
        assert list(path.returns.index) == list(range(n_months))
        ordinals = path.source_dates.year * 12 + path.source_dates.month
        for start in range(0, n_months, block_duration):
            assert (np.diff(ordinals[start : start + block_duration]) == 1).all()


def test_bootstrap_blocks_can_start_on_any_month_without_wrapping(tmp_path):
    loader = make_loader(tmp_path)
    training = loader.training_data()

    path = loader.bootstrap(6 * 5000, seed=0)

    starts = training.dates.get_indexer(path.source_dates[::6])
    assert set(starts) == set(range(len(training.dates) - 6 + 1))


@pytest.mark.parametrize("method", ["bootstrap", "synthetic"])
def test_sampled_rows_match_their_source_month(tmp_path, method):
    loader = make_loader(tmp_path)
    training = loader.training_data().frame

    path = getattr(loader, method)(132, seed=2)

    np.testing.assert_array_equal(path.returns.to_numpy(), training.loc[path.source_dates].to_numpy())


@pytest.mark.parametrize("method", ["bootstrap", "synthetic"])
def test_large_samples_preserve_volatility_and_correlation(tmp_path, method):
    # A long training period keeps the bootstrap's thinner coverage of both ends negligible.
    periods = {**PERIODS, "train_year_start": 1981}
    loader = make_loader(tmp_path, periods=periods)

    def total_returns(frame):
        return pd.DataFrame(
            {
                "equity": frame["equity_price_return"] + frame["equity_dividend_yield"],
                "bond": frame["bond_price_return"] + frame["bond_dividend_yield"],
            }
        )

    expected = total_returns(loader.training_data().frame)
    sampled = total_returns(getattr(loader, method)(100_000, seed=0).returns)

    np.testing.assert_allclose(sampled.std(), expected.std(), rtol=0.02)
    assert sampled.corr().iloc[0, 1] == pytest.approx(expected.corr().iloc[0, 1], abs=0.02)


@pytest.mark.parametrize("method", ["bootstrap", "synthetic"])
def test_seed_controls_the_path(tmp_path, method):
    sample = getattr(make_loader(tmp_path), method)

    pd.testing.assert_frame_equal(sample(120, seed=7).returns, sample(120, seed=7).returns)
    pd.testing.assert_frame_equal(sample(120, seed=7).returns, sample(120, seed=np.random.default_rng(7)).returns)
    assert not sample(120, seed=7).source_dates.equals(sample(120, seed=8).source_dates)


@pytest.mark.parametrize("n_months", [0, -1, 1.5, True])
def test_invalid_sample_length_raises(tmp_path, n_months):
    loader = make_loader(tmp_path)
    with pytest.raises(ValueError):
        loader.bootstrap(n_months)
    with pytest.raises(ValueError):
        loader.synthetic(n_months)


# Warm-up and arguments


@pytest.mark.parametrize("split, first_year", [("validation_data", 2009), ("test_data", 2011)])
def test_warmup_is_the_year_before_the_split(tmp_path, split, first_year):
    data = getattr(make_loader(tmp_path), split)(warmup_months=12)

    assert data.warmup.dates.equals(pd.date_range(f"{first_year - 1}-01-31", periods=12, freq="ME"))
    assert data.episode.dates[0] == pd.Timestamp(f"{first_year}-01-31")


@pytest.mark.parametrize("split, months", [("validation_data", 24), ("test_data", 36)])
def test_warmup_does_not_change_the_episode(tmp_path, split, months):
    get = getattr(make_loader(tmp_path), split)
    plain, warmed = get(), get(warmup_months=12)

    assert len(plain.warmup.dates) == 0 and plain.warmup.frame.empty
    assert len(plain.episode.dates) == months
    pd.testing.assert_frame_equal(plain.episode.frame, warmed.episode.frame)


@pytest.mark.parametrize("split, available", [("validation_data", 96), ("test_data", 120)])
def test_invalid_warmup_raises(tmp_path, split, available):
    get = getattr(make_loader(tmp_path), split)

    assert len(get(available).warmup.dates) == available
    for value in (-1, 1.5, 12.0, True, None, available + 1):
        with pytest.raises(ValueError):
            get(value)


def test_tickers_are_required(tmp_path):
    with pytest.raises(TypeError):
        DataLoader(config_path=write_config(tmp_path))


@pytest.mark.parametrize("tickers", [None, "EQ", ("EQ",), ("EQ", "EQ"), ("EQ", ""), ("EQ", "  "), ("EQ", 5)])
def test_invalid_tickers_raise(tmp_path, tickers):
    prices, dividends = make_market()
    with pytest.raises(ValueError):
        DataLoader(tickers, write_config(tmp_path), market_data=prices, dividends=dividends)


# Downloading


def test_supplied_data_makes_no_network_call(tmp_path, monkeypatch):
    monkeypatch.setattr(yf, "download", lambda *args, **kwargs: pytest.fail("downloaded"))
    make_loader(tmp_path)


def test_download_happens_once_over_the_configured_range(tmp_path, monkeypatch):
    prices, dividends = make_market()
    calls = []

    def fake_download(tickers, **kwargs):
        calls.append((tickers, kwargs))
        return pd.concat({"Close": prices, "Dividends": dividends}, axis=1)

    monkeypatch.setattr(yf, "download", fake_download)
    loader = DataLoader(TICKERS, write_config(tmp_path))
    all_outputs(loader)

    assert len(calls) == 1
    tickers, kwargs = calls[0]
    assert tickers == list(TICKERS)
    assert (kwargs["start"], kwargs["end"]) == ("2000-12-01", "2014-01-01")
    assert kwargs["auto_adjust"] is False and kwargs["actions"] is True
    pd.testing.assert_frame_equal(loader.training_data().frame, make_loader(tmp_path).training_data().frame)


def test_dividends_without_prices_raise(tmp_path):
    _, dividends = make_market()
    with pytest.raises(ValueError):
        DataLoader(TICKERS, write_config(tmp_path), dividends=dividends)
