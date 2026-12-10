"""Time training episodes of ``BogleBalancerEnv`` on synthetic market data (no network).

Run with: .venv\\Scripts\\python -m examples.archived.benchmark_env [--episodes 10] [--runs 3]
"""

import argparse
import statistics
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).parents[2] / "tests"))  # for the synthetic loader

from test_data_loader import make_loader

from utils.portfolio_env.gym_env import DEFAULT_EPISODE_MONTHS, BogleBalancerEnv


def time_episodes(env: BogleBalancerEnv, episodes: int) -> tuple[float, float]:
    """Mean milliseconds per ``reset`` and per full episode of steps, with random actions."""
    rng = np.random.default_rng(0)
    reset_seconds = step_seconds = 0.0
    for seed in range(episodes):
        actions = rng.uniform(-1, 1, size=(DEFAULT_EPISODE_MONTHS, 2)).astype(np.float32)
        start = time.perf_counter()
        env.reset(seed=seed)
        middle = time.perf_counter()
        for action in actions:
            env.step(action)
        reset_seconds += middle - start
        step_seconds += time.perf_counter() - middle
    return 1000 * reset_seconds / episodes, 1000 * step_seconds / episodes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=10, help="train episodes per run")
    parser.add_argument("--runs", type=int, default=3, help="the median over this many runs is reported")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as directory:
        env = BogleBalancerEnv(make_loader(Path(directory)), "train")
        time_episodes(env, 1)  # warm up imports and caches
        runs = [time_episodes(env, args.episodes) for _ in range(args.runs)]

    reset = statistics.median(r for r, _ in runs)
    steps = statistics.median(s for _, s in runs)
    episode = statistics.median(r + s for r, s in runs)
    print(f"median of {args.runs} runs, {args.episodes} episodes each")
    print(f"ms per reset:     {reset:8.1f}")
    print(f"ms per {DEFAULT_EPISODE_MONTHS} steps: {steps:8.1f}")
    print(f"ms per episode:   {episode:8.1f}")


if __name__ == "__main__":
    main()
