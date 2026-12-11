"""Plot the target and actual equity weight of ``models/2026-12-10_17-02-06`` over its validation period.

Each month's target is a cross: blue if the model chose to hold, red if it chose to rebalance. A second line
shows the weight the portfolio actually had. The policy is frozen.

Run from the repository root with
``.venv/Scripts/python.exe visualizations/model_plotting/2026-12-10_17-02-06/plot_target_equity_weight.py``.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import gymnasium
import pandas as pd

OUTPUT_DIR = Path(__file__).resolve().parent
REPO_ROOT = OUTPUT_DIR.parents[2]
if str(REPO_ROOT) not in sys.path:  # running a file by path does not put the repository on the path
    sys.path.insert(0, str(REPO_ROOT))

from stable_baselines3.common.vec_env import DummyVecEnv

from strategies.rl_ppo import load_frozen
from utils.data_loader.data_loader import DataLoader
from utils.model_plotting.model_plotting import (
    _read_metadata,
    _warn_if_settings_changed,
)
from utils.portfolio_env.gym_env import BogleBalancerEnv
from utils.portfolio_env.portfolio_env import STATE_FEATURES

MODEL_DIR = REPO_ROOT / "models" / OUTPUT_DIR.name
TARGET_COLOR = "#8a8a8a"
ACTUAL_COLOR = "#0b0b0b"
HOLD_COLOR = "#2a78d6"  # blue
REBALANCE_COLOR = "#e34948"  # red


class _ReportEquityWeight(gymnasium.Wrapper):
    """Adds the actual equity weight to ``info``, read from the observation before it is normalised.

    ``info`` is used because the vec env resets itself on the last step and drops that observation.
    """

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        info["equity_weight"] = float(observation[STATE_FEATURES.index("equity_weight")])
        return observation, reward, terminated, truncated, info


def target_weight_history(model_dir: Path | str = MODEL_DIR, loader: DataLoader | None = None) -> pd.DataFrame:
    """The model's decision and the resulting equity weight for every month of the validation period.

    The result is indexed by ``date`` (the end of the month the decision applies to) and has the columns
    ``target_equity_weight``, ``hold`` and ``equity_weight`` (the actual weight at ``date``, after that
    month's trades and market move). Without ``loader``, market data for the tickers used in training is
    downloaded. The model folder holds a pickle, so only load folders you trust.
    """
    model_dir = Path(model_dir)
    metadata = _read_metadata(model_dir)
    _warn_if_settings_changed(metadata)
    if loader is None:
        baseline = metadata["settings"]["baseline"]
        loader = DataLoader((baseline["us_equities_ticker"], baseline["us_bonds_ticker"]))

    env = BogleBalancerEnv(loader, "val")
    periods = metadata["data_loader_config"]["periods"]
    expected = (periods["val_year_start"], periods["val_year_end"])
    covered = (int(env.episode_dates[0].year), int(env.episode_dates[-1].year))
    if covered != expected:
        raise ValueError(
            f"The validation data covers {covered[0]}-{covered[1]}, not {expected[0]}-{expected[1]}: "
            "the data loader config has changed since this model was trained"
        )

    model, vec_env = load_frozen(model_dir, DummyVecEnv([lambda: _ReportEquityWeight(env)]))
    rows = []
    try:
        observation = vec_env.reset()
        done = False
        while not done:
            action, _ = model.predict(observation, deterministic=True)
            observation, _, dones, infos = vec_env.step(action)
            rows.append({key: infos[0][key] for key in ("date", "target_equity_weight", "hold", "equity_weight")})
            done = bool(dones[0])
    finally:
        vec_env.close()

    frame = pd.DataFrame(rows)
    frame["date"] = pd.to_datetime(frame["date"])
    return frame.set_index("date")


def plot_target_weight(frame: pd.DataFrame, output_path: Path | str) -> None:
    """Draw the target (with one cross per month) and actual weights of :func:`target_weight_history` to a PNG."""
    # A bare Figure never opens a window or joins pyplot's global state, so there is nothing to close.
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    figure = Figure(figsize=(11, 6), layout="constrained")
    axes = figure.subplots()
    weight = frame["target_equity_weight"]
    axes.plot(frame.index, weight, color=TARGET_COLOR, linewidth=1.5, label="Target weight")
    axes.plot(frame.index, frame["equity_weight"], color=ACTUAL_COLOR, linewidth=2, label="Actual weight")
    for hold, color, label in ((True, HOLD_COLOR, "Hold"), (False, REBALANCE_COLOR, "Rebalance (hold = false)")):
        months = weight[frame["hold"] == hold]
        axes.plot(
            months.index,
            months,
            linestyle="none",
            marker="x",
            markersize=7,
            markeredgewidth=2,
            color=color,
            label=f"{label}: {len(months)} months",
            zorder=3,
        )

    first, last = frame.index[0].year, frame.index[-1].year
    axes.set_title(f"Target and actual equity weight, validation period {first}–{last}", fontweight="bold")
    axes.set_ylabel("Equity weight")
    axes.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    axes.grid(alpha=0.25)
    axes.spines[["top", "right"]].set_visible(False)
    figure.legend(loc="outside lower center", ncols=4, frameon=False)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    frame = target_weight_history()
    first, last = frame.index[0].year, frame.index[-1].year
    output_path = OUTPUT_DIR / f"target_equity_weight_{first}-{last}.png"
    plot_target_weight(frame, output_path)
    print(f"Saved plot to {output_path}")
    print(
        f"{len(frame)} months, mean target equity weight {frame['target_equity_weight'].mean():.4f}, "
        f"hold in {frame['hold'].sum()} of them"
    )


if __name__ == "__main__":
    main()
