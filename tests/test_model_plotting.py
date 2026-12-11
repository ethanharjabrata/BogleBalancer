import json
import logging
import shutil

import numpy as np
import pandas as pd
import pytest
from test_data_loader import PERIODS

from strategies import rl_ppo
from utils.model_plotting.model_plotting import (
    main,
    plot_portfolio_value,
    portfolio_value_history,
)
from utils.portfolio_env.portfolio_env import WARMUP_MONTHS

VAL_YEARS = (PERIODS["val_year_start"], PERIODS["val_year_end"])
TEST_YEARS = (PERIODS["test_year_start"], PERIODS["test_year_end"])


@pytest.fixture(scope="module")
def trained(loader, tmp_path_factory):
    """A tiny model trained on the synthetic data, with metadata that matches the ``loader`` fixture."""
    directory = tmp_path_factory.mktemp("model_plotting")
    outcome = rl_ppo.train(
        models_dir=directory / "models",
        logs_dir=directory / "logs",
        loader=loader,
        overrides={
            "n_envs": 1,
            "n_steps": 8,
            "batch_size": 4,
            "max_episodes": 1,
            "min_episodes": 1,
            "validation_frequency": 1,
        },
    )
    # train() records the repository's data config, not the fixture's.
    path = outcome.path / rl_ppo.METADATA_FILE
    metadata = json.loads(path.read_text(encoding="utf-8"))
    metadata["data_loader_config"]["periods"] = PERIODS
    path.write_text(json.dumps(metadata), encoding="utf-8")
    return outcome


def copy_with_metadata(trained, tmp_path, edit):
    folder = tmp_path / "model"
    shutil.copytree(trained.path, folder)
    path = folder / rl_ppo.METADATA_FILE
    metadata = json.loads(path.read_text(encoding="utf-8"))
    edit(metadata)
    path.write_text(json.dumps(metadata), encoding="utf-8")
    return folder


@pytest.mark.parametrize("years", [VAL_YEARS, TEST_YEARS], ids=["val", "test"])
def test_history_layout(trained, loader, years):
    frame = portfolio_value_history(trained.path, years, loader)

    assert list(frame.columns) == ["value", "baseline_value", "phase"]
    assert isinstance(frame.index, pd.DatetimeIndex)
    assert frame.index.name == "date"
    agent_months = 12 * (years[1] - years[0] + 1)
    assert list(frame["phase"]) == ["warmup"] * WARMUP_MONTHS + ["agent"] * agent_months
    assert frame.index.is_monotonic_increasing
    assert frame.index.is_unique
    assert frame.index.is_month_end.all()
    assert frame.index[0].year == years[0] - 1
    assert frame.index[WARMUP_MONTHS].year == years[0]
    assert frame.index[-1].year == years[1]
    assert np.isfinite(frame[["value", "baseline_value"]].to_numpy()).all()
    assert (frame["value"] > 0).all()


def test_warmup_value_is_the_baseline(trained, loader):
    frame = portfolio_value_history(trained.path, VAL_YEARS, loader)
    warmup = frame[frame["phase"] == "warmup"]
    np.testing.assert_array_equal(warmup["value"], warmup["baseline_value"])


def test_terminal_value_matches_training_validation(trained, loader):
    frame = portfolio_value_history(str(trained.path), list(VAL_YEARS), loader)
    assert frame["value"].iloc[-1] == pytest.approx(trained.best.final_value, rel=1e-9)
    assert frame["baseline_value"].iloc[-1] == pytest.approx(trained.best.final_baseline_value, rel=1e-9)


@pytest.mark.parametrize(
    "years",
    [(VAL_YEARS[0], VAL_YEARS[0]), (VAL_YEARS[0], TEST_YEARS[1]), (VAL_YEARS[1], VAL_YEARS[0]), (1900, 1901)],
)
def test_unmatched_years_raise(trained, loader, years):
    with pytest.raises(ValueError, match=f"{VAL_YEARS[0]}-{VAL_YEARS[1]}.*{TEST_YEARS[0]}-{TEST_YEARS[1]}"):
        portfolio_value_history(trained.path, years, loader)


def test_data_not_matching_metadata_raises(trained, loader, tmp_path):
    """The metadata names a validation period that the loader's config no longer has."""

    def edit(metadata):
        metadata["data_loader_config"]["periods"] = {**PERIODS, "val_year_start": VAL_YEARS[0] - 1}

    folder = copy_with_metadata(trained, tmp_path, edit)
    with pytest.raises(ValueError, match="config has changed"):
        portfolio_value_history(folder, (VAL_YEARS[0] - 1, VAL_YEARS[1]), loader)


def test_missing_folder_raises(loader, tmp_path):
    with pytest.raises(FileNotFoundError, match="does not exist"):
        portfolio_value_history(tmp_path / "nope", VAL_YEARS, loader)


def test_missing_metadata_raises(loader, tmp_path):
    with pytest.raises(FileNotFoundError, match=rl_ppo.METADATA_FILE):
        portfolio_value_history(tmp_path, VAL_YEARS, loader)


@pytest.mark.parametrize("section", ["inflows", "baseline"])
def test_changed_settings_only_warn(trained, loader, tmp_path, caplog, section):
    folder = copy_with_metadata(trained, tmp_path, lambda metadata: metadata["settings"][section].update(extra=1))
    with caplog.at_level(logging.WARNING):
        frame = portfolio_value_history(folder, VAL_YEARS, loader)
    assert len(frame) > WARMUP_MONTHS
    assert f"The {section} settings" in caplog.text


def test_matching_settings_do_not_warn(trained, loader, caplog):
    with caplog.at_level(logging.WARNING):
        portfolio_value_history(trained.path, VAL_YEARS, loader)
    assert "differ from those used in training" not in caplog.text


def test_plot_writes_png_and_returns_the_frame(trained, loader, tmp_path):
    output = tmp_path / "nested" / "plot.png"
    plotted = plot_portfolio_value(trained.path, VAL_YEARS, output, loader)

    assert output.read_bytes().startswith(b"\x89PNG")
    pd.testing.assert_frame_equal(plotted, portfolio_value_history(trained.path, VAL_YEARS, loader))


def test_cli_prints_path_and_terminal_value(trained, loader, tmp_path, monkeypatch, capsys):
    # The CLI builds its own loader, which would download from Yahoo.
    monkeypatch.setattr("utils.model_plotting.model_plotting.DataLoader", lambda tickers: loader)
    output = tmp_path / "cli.png"
    main([str(trained.path), "--years", *map(str, VAL_YEARS), "--output", str(output)])

    printed = capsys.readouterr().out
    assert output.is_file()
    assert str(output) in printed
    assert f"${trained.best.final_value:,.2f}" in printed
