import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest
from matplotlib.colors import to_hex
from matplotlib.figure import Figure

SCRIPT = (
    Path(__file__).resolve().parents[1] / "visualizations" / "convergence_analysis" / "plot_seed_comparison.py"
)
_spec = importlib.util.spec_from_file_location("plot_seed_comparison", SCRIPT)
script = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(script)


def make_frame(targets, holds, actuals):
    return pd.DataFrame(
        {"target_equity_weight": targets, "hold": holds, "equity_weight": actuals},
        index=pd.date_range("2015-01-31", periods=len(targets), freq="ME", name="date"),
    )


@pytest.fixture
def reference():
    return make_frame([0.9, 0.8, 0.7, 0.6], [True, False, True, True], [0.75, 0.8, 0.78, 0.76])


@pytest.fixture
def other():
    return make_frame([1.0, 0.9, 0.9, 0.5], [True, True, False, True], [0.7, 0.72, 0.9, 0.8])


@pytest.fixture
def capture(monkeypatch):
    saved = []
    original = Figure.savefig

    def record(figure, *args, **kwargs):
        saved.append(figure)
        original(figure, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", record)
    return saved


def test_writes_png_and_creates_parent_folders(reference, other, tmp_path):
    output = tmp_path / "nested" / "deeper" / "plot.png"
    script.plot_seed_comparison(reference, other, 42, 43, output)
    assert output.read_bytes().startswith(b"\x89PNG")


def test_draws_expected_data_for_all_four_lines(reference, other, tmp_path, capture):
    script.plot_seed_comparison(reference, other, 42, 43, tmp_path / "plot.png")
    ref_target, ref_actual, other_target, other_actual, *_ = capture[0].axes[0].get_lines()
    assert list(ref_target.get_ydata()) == [0.9, 0.8, 0.7, 0.6]
    assert list(ref_actual.get_ydata()) == [0.75, 0.8, 0.78, 0.76]
    assert list(other_target.get_ydata()) == [1.0, 0.9, 0.9, 0.5]
    assert list(other_actual.get_ydata()) == [0.7, 0.72, 0.9, 0.8]


def test_markers_are_blue_for_hold_red_for_rebalance_and_shaped_by_seed(reference, other, tmp_path, capture):
    script.plot_seed_comparison(reference, other, 42, 43, tmp_path / "plot.png")
    markers = capture[0].axes[0].get_lines()[4:]
    by_key = {(m.get_marker(), to_hex(m.get_color())): list(m.get_ydata()) for m in markers}
    assert by_key == {
        ("x", script.HOLD_COLOR): [0.9, 0.7, 0.6],
        ("x", script.REBALANCE_COLOR): [0.8],
        ("o", script.HOLD_COLOR): [1.0, 0.9, 0.5],
        ("o", script.REBALANCE_COLOR): [0.9],
    }
    assert all(m.get_markerfacecolor() == "none" for m in markers if m.get_marker() == "o")


def test_y_limits_are_fixed_and_title_names_the_seeds(reference, other, tmp_path, capture):
    script.plot_seed_comparison(reference, other, 42, 44, tmp_path / "plot.png")
    axes = capture[0].axes[0]
    assert axes.get_ylim() == script.Y_LIMITS
    assert axes.get_title().startswith("Seed 42 vs seed 44")


@pytest.mark.parametrize("hold", [True, False])
def test_seed_that_never_rebalances_or_never_holds_does_not_crash(reference, tmp_path, hold):
    other = make_frame([0.9, 0.9, 0.9, 0.9], [hold] * 4, [0.8] * 4)
    output = tmp_path / "plot.png"
    script.plot_seed_comparison(reference, other, 42, 45, output)
    assert output.read_bytes().startswith(b"\x89PNG")


def write_model(models_dir, folder, seed):
    (models_dir / folder).mkdir(parents=True)
    (models_dir / folder / "metadata.json").write_text(json.dumps({"config": {"random_seed": seed}}))


def test_seed_mismatch_raises_value_error(tmp_path):
    write_model(tmp_path, "a", 42)
    write_model(tmp_path, "b", 99)
    with pytest.raises(ValueError, match="seed 99"):
        script.check_seeds({42: "a", 43: "b"}, tmp_path)


def test_matching_seeds_pass(tmp_path):
    write_model(tmp_path, "a", 42)
    write_model(tmp_path, "b", 43)
    assert set(script.check_seeds({42: "a", 43: "b"}, tmp_path)) == {42, 43}


def test_summary_differences_are_zero_for_the_reference(reference, other):
    metadata = {s: {"validation": {"score": 0.01 * s}} for s in (42, 43)}
    summary = script.summarize({42: reference, 43: other}, metadata, 42)
    assert summary.loc[42, ["target_diff_pp", "actual_diff_pp"]].tolist() == [0.0, 0.0]
    assert summary.loc[43, "rebalance_months"] == 1
    assert summary.loc[43, "target_diff_pp"] == pytest.approx(100 * (0.1 + 0.1 + 0.2 + 0.1) / 4)
    assert summary.loc[43, "final_actual_weight"] == 0.8
