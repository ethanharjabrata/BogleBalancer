import importlib.util
from pathlib import Path

import pandas as pd
import pytest
from matplotlib.colors import to_hex
from matplotlib.figure import Figure
from test_data_loader import PERIODS
from test_model_plotting import (  # noqa: F401  (``trained`` is a fixture)
    copy_with_metadata,
    trained,
)

from strategies.rl_ppo import load_frozen
from utils.portfolio_env.gym_env import BogleBalancerEnv
from utils.portfolio_env.portfolio_env import STATE_FEATURES

SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "visualizations"
    / "model_plotting"
    / "2026-12-10_17-02-06"
    / "plot_target_equity_weight.py"
)
# The folder name is not a valid module name, so the script is loaded from its path.
_spec = importlib.util.spec_from_file_location("plot_target_equity_weight", SCRIPT)
script = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(script)


def test_history_covers_only_the_validation_period(trained, loader):  # noqa: F811
    frame = script.target_weight_history(trained.path, loader)

    first, last = PERIODS["val_year_start"], PERIODS["val_year_end"]
    expected = pd.date_range(f"{first}-01-31", f"{last}-12-31", freq="ME")
    assert list(frame.index) == list(expected)
    assert list(frame.columns) == ["target_equity_weight", "hold", "equity_weight"]
    assert frame["target_equity_weight"].between(0, 1).all()
    assert frame["equity_weight"].between(0, 1).all()
    assert frame["hold"].dtype == bool


def test_history_matches_training_validation(trained, loader):  # noqa: F811
    frame = script.target_weight_history(trained.path, loader)
    assert frame["target_equity_weight"].mean() == pytest.approx(trained.best.mean_target_equity_weight, rel=1e-6)


def test_actual_weight_matches_a_direct_replay(trained, loader):  # noqa: F811
    """Every month, the last one included, matches the env stepped without a vec env."""
    frame = script.target_weight_history(trained.path, loader)
    model, normalizer = load_frozen(trained.path)
    env = BogleBalancerEnv(loader, "val")
    observation, _ = env.reset()
    weights, done = [], False
    while not done:
        action, _ = model.predict(normalizer.normalize_obs(observation), deterministic=True)
        observation, _, _, done, _ = env.step(action)
        weights.append(observation[STATE_FEATURES.index("equity_weight")])

    assert list(frame["equity_weight"]) == pytest.approx(weights, rel=1e-6)


def test_data_not_matching_metadata_raises(trained, loader, tmp_path):  # noqa: F811
    def edit(metadata):
        metadata["data_loader_config"]["periods"] = {**PERIODS, "val_year_start": PERIODS["val_year_start"] - 1}

    folder = copy_with_metadata(trained, tmp_path, edit)
    with pytest.raises(ValueError, match="config has changed"):
        script.target_weight_history(folder, loader)


def test_crosses_are_blue_for_hold_and_red_otherwise(tmp_path, monkeypatch):
    frame = pd.DataFrame(
        {
            "target_equity_weight": [0.9, 0.8, 0.7, 0.6],
            "hold": [True, False, True, True],
            "equity_weight": [0.75, 0.8, 0.78, 0.76],
        },
        index=pd.date_range("2015-01-31", periods=4, freq="ME", name="date"),
    )
    saved = []
    original = Figure.savefig

    def capture(figure, *args, **kwargs):
        saved.append(figure)
        original(figure, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", capture)
    output = tmp_path / "nested" / "plot.png"
    script.plot_target_weight(frame, output)

    assert output.read_bytes().startswith(b"\x89PNG")
    target, actual, *crosses = saved[0].axes[0].get_lines()
    assert list(target.get_ydata()) == [0.9, 0.8, 0.7, 0.6]
    assert list(actual.get_ydata()) == [0.75, 0.8, 0.78, 0.76]
    by_color = {to_hex(c.get_color()): list(c.get_ydata()) for c in crosses}
    assert by_color == {script.HOLD_COLOR: [0.9, 0.7, 0.6], script.REBALANCE_COLOR: [0.8]}
    assert all(c.get_marker() == "x" for c in crosses)
