"""Compare PPO models trained with different random seeds against the seed 42 model.

For each compared seed this writes ``seed42_vs_seed<N>.png`` next to this script: the target and actual equity
weight of both models over the validation period. Each month's target carries a marker (cross for seed 42,
hollow circle for the other seed), blue if the model held and red if it rebalanced. A summary table is printed.

Run from the repository root with ``.venv/Scripts/python.exe visualizations/convergence_analysis/plot_seed_comparison.py``.
"""
from __future__ import annotations

import importlib.util
import logging
import sys
from pathlib import Path

import pandas as pd

OUTPUT_DIR = Path(__file__).resolve().parent
REPO_ROOT = OUTPUT_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:  # running a file by path does not put the repository on the path
    sys.path.insert(0, str(REPO_ROOT))

from utils.data_loader.data_loader import DataLoader
from utils.model_plotting.model_plotting import _read_metadata

MODELS_DIR = REPO_ROOT / "models"
REFERENCE_SEED = 42
# Explicit, because several folders were trained with seed 42.
SEED_MODELS = {
    42: "2026-12-10_17-02-06",
    43: "2026-12-11_20-03-30",
    44: "2026-12-11_21-20-48",
    45: "2026-12-11_21-58-00",
    46: "2026-12-11_22-53-15",
}

REFERENCE_ACTUAL_COLOR = "#0b0b0b"
REFERENCE_TARGET_COLOR = "#8a8a8a"
OTHER_COLOR = "#1baf7a"
HOLD_COLOR = "#2a78d6"  # blue
REBALANCE_COLOR = "#e34948"  # red
Y_LIMITS = (-0.02, 1.02)  # shared by every figure so they can be compared side by side

_PLOT_SCRIPT = REPO_ROOT / "visualizations" / "model_plotting" / "2026-12-10_17-02-06" / "plot_target_equity_weight.py"


def _load_replay_module():
    # The script's folder name is not a valid module name, so it is loaded from its path.
    spec = importlib.util.spec_from_file_location("plot_target_equity_weight", _PLOT_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_seeds(seed_models: dict[int, str], models_dir: Path | str = MODELS_DIR) -> dict[int, dict]:
    """Read each model's metadata and check that ``config.random_seed`` matches its key; returns the metadata."""
    metadata = {}
    for seed, folder in seed_models.items():
        recorded = _read_metadata(Path(models_dir) / folder)["config"]["random_seed"]
        if recorded != seed:
            raise ValueError(f"Model folder {folder} was trained with seed {recorded}, but is listed as seed {seed}")
        metadata[seed] = _read_metadata(Path(models_dir) / folder)
    return metadata


def plot_seed_comparison(
    reference: pd.DataFrame,
    other: pd.DataFrame,
    reference_seed: int,
    other_seed: int,
    output_path: Path | str,
) -> None:
    """Draw two :func:`target_weight_history` frames on one axes and save a PNG.

    The first four lines are the reference target, reference actual, other target and other actual weights;
    after those come one marker series per seed and decision.
    """
    # A bare Figure never opens a window or joins pyplot's global state, so there is nothing to close.
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    figure = Figure(figsize=(11, 6), layout="constrained")
    axes = figure.subplots()
    ref_name, other_name = f"seed {reference_seed}", f"seed {other_seed}"
    axes.plot(reference.index, reference["target_equity_weight"], color=REFERENCE_TARGET_COLOR, linestyle="--",
              linewidth=1.2, label=f"Target weight, {ref_name}")
    axes.plot(reference.index, reference["equity_weight"], color=REFERENCE_ACTUAL_COLOR, linewidth=2,
              label=f"Actual weight, {ref_name}")
    axes.plot(other.index, other["target_equity_weight"], color=OTHER_COLOR, linestyle="--", linewidth=1.2,
              label=f"Target weight, {other_name}")
    axes.plot(other.index, other["equity_weight"], color=OTHER_COLOR, linewidth=2, label=f"Actual weight, {other_name}")

    decisions = ((True, HOLD_COLOR, "hold"), (False, REBALANCE_COLOR, "rebalance"))
    for frame, name, marker, size, hollow in (
        (reference, ref_name, "x", 7, False),
        (other, other_name, "o", 11, True),
    ):
        weight = frame["target_equity_weight"]
        for hold, color, word in decisions:
            months = weight[frame["hold"] == hold]
            axes.plot(
                months.index,
                months,
                linestyle="none",
                marker=marker,
                markersize=size,
                markeredgewidth=1.8 if hollow else 2,
                markerfacecolor="none" if hollow else color,
                color=color,
                label=f"{name}, {word}: {len(months)} months",
                zorder=3,
            )

    first, last = reference.index[0].year, reference.index[-1].year
    axes.set_title(f"Seed {reference_seed} vs seed {other_seed}: equity weight, validation period {first}–{last}",
                   fontweight="bold")
    axes.set_ylabel("Equity weight")
    axes.set_ylim(*Y_LIMITS)
    axes.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    axes.grid(alpha=0.25)
    axes.spines[["top", "right"]].set_visible(False)
    figure.legend(loc="outside lower center", ncols=4, frameon=False)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150)


def summarize(histories: dict[int, pd.DataFrame], metadata: dict[int, dict], reference_seed: int) -> pd.DataFrame:
    """One row per seed; the differences are mean absolute differences from the reference, in percentage points."""
    reference = histories[reference_seed]
    rows = {}
    for seed, frame in histories.items():
        rows[seed] = {
            "validation_score": metadata[seed]["validation"]["score"],
            "mean_target_weight": frame["target_equity_weight"].mean(),
            "rebalance_months": int((~frame["hold"]).sum()),
            "final_actual_weight": frame["equity_weight"].iloc[-1],
            "target_diff_pp": 100 * (frame["target_equity_weight"] - reference["target_equity_weight"]).abs().mean(),
            "actual_diff_pp": 100 * (frame["equity_weight"] - reference["equity_weight"]).abs().mean(),
        }
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("seed")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    metadata = check_seeds(SEED_MODELS)
    baseline = metadata[REFERENCE_SEED]["settings"]["baseline"]
    loader = DataLoader((baseline["us_equities_ticker"], baseline["us_bonds_ticker"]))
    replay = _load_replay_module().target_weight_history

    histories = {seed: replay(MODELS_DIR / folder, loader) for seed, folder in SEED_MODELS.items()}
    for seed, frame in histories.items():
        expected = metadata[seed]["validation"]["mean_target_equity_weight"]
        actual = frame["target_equity_weight"].mean()
        if abs(actual - expected) > 1e-4 * abs(expected):
            print(f"WARNING: seed {seed} replayed mean target weight {actual:.6f} != recorded {expected:.6f}")

    for seed in SEED_MODELS:
        if seed == REFERENCE_SEED:
            continue
        path = OUTPUT_DIR / f"seed{REFERENCE_SEED}_vs_seed{seed}.png"
        plot_seed_comparison(histories[REFERENCE_SEED], histories[seed], REFERENCE_SEED, seed, path)
        print(f"Saved plot to {path}")

    summary = summarize(histories, metadata, REFERENCE_SEED)
    print(summary.to_string(float_format=lambda value: f"{value:.4f}"))


if __name__ == "__main__":
    main()
