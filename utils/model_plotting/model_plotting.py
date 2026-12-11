"""Replay a saved model over the validation or test period and plot the portfolio value.

The policy is frozen: weights and observation statistics are loaded from the model folder and never updated.

Run with ``uv run python -m utils.model_plotting.model_plotting models/<folder> --years 2015 2019``.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd
from stable_baselines3.common.vec_env import DummyVecEnv

from strategies.baseline import SETTINGS_PATH, load_settings
from strategies.rl_ppo import METADATA_FILE, REPO_ROOT, load_frozen
from utils.data_loader.data_loader import DataLoader
from utils.portfolio_env.gym_env import make_env
from utils.portfolio_env.portfolio_env import WARMUP_MONTHS, PortfolioEnv

OUTPUT_DIR = REPO_ROOT / "visualizations" / "model_plotting"
SPLIT_NAMES = {"val": "validation", "test": "test"}
WARMUP_COLOR = "#8a8a8a"
AGENT_COLOR = "#2a78d6"
BASELINE_COLOR = "#eb6834"
_TEXT_COLOR = "#52514e"

logger = logging.getLogger(__name__)


def _read_metadata(model_dir: Path) -> dict[str, Any]:
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Model folder does not exist: {model_dir}")
    path = model_dir / METADATA_FILE
    if not path.is_file():
        raise FileNotFoundError(f"Saved model folder {model_dir} has no {METADATA_FILE}")
    return json.loads(path.read_text(encoding="utf-8"))


def _split_mode(metadata: dict[str, Any], years: tuple[int, int]) -> str:
    """``"val"`` or ``"test"``, whichever period used in training matches ``years`` exactly."""
    periods = metadata["data_loader_config"]["periods"]
    ranges = {mode: (periods[f"{mode}_year_start"], periods[f"{mode}_year_end"]) for mode in SPLIT_NAMES}
    for mode, period in ranges.items():
        if years == period:
            return mode
    valid = " or ".join(f"{first}-{last} ({SPLIT_NAMES[mode]})" for mode, (first, last) in ranges.items())
    raise ValueError(f"years must be {valid}, got {years[0]}-{years[1]}")


def _warn_if_settings_changed(metadata: dict[str, Any]) -> None:
    current, trained = load_settings(SETTINGS_PATH), metadata.get("settings", {})
    changed = [name for name in ("inflows", "baseline") if current.get(name) != trained.get(name)]
    if changed:
        logger.warning(
            "The %s settings in %s differ from those used in training, so this replay will not match it",
            " and ".join(changed),
            SETTINGS_PATH,
        )


def portfolio_value_history(
    model_dir: Path | str,
    years: tuple[int, int],
    loader: DataLoader | None = None,
) -> pd.DataFrame:
    """Month-end portfolio values of a saved model over its validation or test period.

    ``years`` is ``(first_year, last_year)``, inclusive, and must be one of the two periods recorded in
    the model's metadata. Without ``loader``, market data for the tickers used in training is downloaded.

    The result is indexed by ``date`` and has the columns ``value``, ``baseline_value`` and ``phase``:
    first the ``WARMUP_MONTHS`` months run with the baseline (``"warmup"``), then one row per month
    controlled by the agent (``"agent"``). The model folder holds a pickle, so only load folders you trust.
    """
    model_dir = Path(model_dir)
    metadata = _read_metadata(model_dir)
    years = tuple(years)
    mode = _split_mode(metadata, years)
    _warn_if_settings_changed(metadata)
    if loader is None:
        baseline = metadata["settings"]["baseline"]
        loader = DataLoader((baseline["us_equities_ticker"], baseline["us_bonds_ticker"]))

    data = loader.validation_data(WARMUP_MONTHS) if mode == "val" else loader.test_data(WARMUP_MONTHS)
    covered = (int(data.episode.dates[0].year), int(data.episode.dates[-1].year))
    if covered != years:
        raise ValueError(
            f"The {SPLIT_NAMES[mode]} data covers {covered[0]}-{covered[1]}, not {years[0]}-{years[1]}: "
            "the data loader config has changed since this model was trained"
        )

    # Month 0 (value 0, before the first contribution) is left out.
    inner = PortfolioEnv.from_evaluation(data)
    warmup_values = inner.baseline_values[1 : WARMUP_MONTHS + 1]
    dates = list(inner.dates[1 : WARMUP_MONTHS + 1])
    values, baseline_values = list(warmup_values), list(warmup_values)

    model, env = load_frozen(model_dir, DummyVecEnv([make_env(loader, mode)]))
    try:
        observation = env.reset()
        done = False
        while not done:
            action, _ = model.predict(observation, deterministic=True)
            observation, _, dones, infos = env.step(action)
            # The vec env resets itself on the last step, so the final values only exist in this info.
            dates.append(pd.Timestamp(infos[0]["date"]))
            values.append(infos[0]["value"])
            baseline_values.append(infos[0]["baseline_value"])
            done = bool(dones[0])
    finally:
        env.close()

    agent_months = len(values) - WARMUP_MONTHS
    return pd.DataFrame(
        {
            "value": values,
            "baseline_value": baseline_values,
            "phase": ["warmup"] * WARMUP_MONTHS + ["agent"] * agent_months,
        },
        index=pd.DatetimeIndex(dates, name="date"),
    )


def _default_output_path(model_dir: Path, years: tuple[int, int]) -> Path:
    return OUTPUT_DIR / model_dir.resolve().name / f"portfolio_value_{years[0]}-{years[1]}.png"


def _save_figure(frame: pd.DataFrame, split: str, years: tuple[int, int], output_path: Path) -> None:
    # A bare Figure never opens a window or joins pyplot's global state, so there is nothing to close.
    from matplotlib.figure import Figure
    from matplotlib.ticker import StrMethodFormatter

    warmup = frame[frame["phase"] == "warmup"]
    joined = frame.iloc[len(warmup) - 1 :]  # starts at the last warm-up point, so the lines have no gap
    contribution = load_settings(SETTINGS_PATH)["inflows"]["value"]

    figure = Figure(figsize=(11, 6), layout="constrained")
    axes = figure.subplots()
    axes.plot(warmup.index, warmup["value"], color=WARMUP_COLOR, linewidth=2, label="Warm-up (baseline)")
    axes.plot(joined.index, joined["value"], color=AGENT_COLOR, linewidth=2, label="Agent")
    axes.plot(
        joined.index,
        joined["baseline_value"],
        color=BASELINE_COLOR,
        linewidth=2,
        linestyle="--",
        label="Baseline strategy",
    )
    axes.axvline(warmup.index[-1], color=WARMUP_COLOR, linewidth=1, linestyle=":")

    # The higher of the two terminal values is labelled above its point and the lower one below.
    last = frame.iloc[-1]
    agent_on_top = last["value"] >= last["baseline_value"]
    for column, name, color, on_top in (
        ("value", "Agent", AGENT_COLOR, agent_on_top),
        ("baseline_value", "Baseline", BASELINE_COLOR, not agent_on_top),
    ):
        axes.plot(frame.index[-1], last[column], marker="o", markersize=6, color=color)
        axes.annotate(
            f"{name} ${last[column]:,.0f}",
            (frame.index[-1], last[column]),
            xytext=(8, 5 if on_top else -5),
            textcoords="offset points",
            va="bottom" if on_top else "top",
            color=_TEXT_COLOR,
            fontsize=9,
        )
    # Room on the right for the terminal value labels.
    span = frame.index[-1] - frame.index[0]
    axes.set_xlim(frame.index[0] - span * 0.02, frame.index[-1] + span * 0.17)

    figure.suptitle(f"Portfolio value, {split} period {years[0]}–{years[1]}", fontweight="bold")
    # "\$" stops matplotlib reading the dollar signs as math delimiters.
    axes.set_title(
        f"Includes the \\${contribution:,.0f} monthly contributions; "
        f"{warmup.index[0].year} is the baseline warm-up",
        fontsize=10,
        color=_TEXT_COLOR,
    )
    axes.set_ylabel("Portfolio value ($)")
    axes.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    axes.grid(alpha=0.25)
    axes.spines[["top", "right"]].set_visible(False)
    axes.legend(loc="upper left", frameon=False)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150)


def plot_portfolio_value(
    model_dir: Path | str,
    years: tuple[int, int],
    output_path: Path | str | None = None,
    loader: DataLoader | None = None,
) -> pd.DataFrame:
    """Plot :func:`portfolio_value_history` to a PNG and return the plotted frame.

    Without ``output_path`` the file goes to
    ``visualizations/model_plotting/<model folder name>/portfolio_value_<first>-<last>.png``.
    """
    model_dir, years = Path(model_dir), tuple(years)
    frame = portfolio_value_history(model_dir, years, loader)
    split = SPLIT_NAMES[_split_mode(_read_metadata(model_dir), years)]
    output_path = _default_output_path(model_dir, years) if output_path is None else Path(output_path)
    _save_figure(frame, split, years, output_path)
    return frame


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Plot a saved model's portfolio value over time.")
    parser.add_argument("model_dir", type=Path, help="saved model folder, e.g. models/<datetime>")
    parser.add_argument(
        "--years",
        type=int,
        nargs=2,
        required=True,
        metavar=("FIRST", "LAST"),
        help="the model's validation or test period",
    )
    parser.add_argument("--output", type=Path, help="PNG to write (default: under visualizations/model_plotting/)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    years = tuple(args.years)
    output_path = args.output or _default_output_path(args.model_dir, years)
    frame = plot_portfolio_value(args.model_dir, years, output_path)
    print(f"Saved plot to {output_path}")
    print(f"Terminal value: ${frame['value'].iloc[-1]:,.2f}")


if __name__ == "__main__":
    main()
