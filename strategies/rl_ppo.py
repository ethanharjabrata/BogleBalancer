"""Train a PPO agent on ``BogleBalancerEnv`` with early stopping on the validation split.

Market, trading, reward and observation logic all live in the environment. This module only runs the
training loop, scores the frozen policy on the validation split, decides when to stop and saves the best
model of the run to ``models/{datetime}``. Each validation score is also appended to
``training_logs/{run start}/training.log``. The held-out final split is never read here.

Run with ``uv run python -m strategies.rl_ppo``.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import csv
import hashlib
import json
import logging
import math
import os
import shutil
import subprocess
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import gymnasium
import numpy as np
import stable_baselines3
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import (
    DummyVecEnv,
    SubprocVecEnv,
    VecEnv,
    VecNormalize,
)

from strategies.baseline import SETTINGS_PATH, load_settings
from utils.data_loader.data_loader import CONFIG_PATH as DATA_CONFIG_PATH
from utils.data_loader.data_loader import DataLoader
from utils.portfolio_env.gym_env import DEFAULT_EPISODE_MONTHS, make_env
from utils.scoring_funcs.scoring_funcs import CONFIG_PATH as SCORING_CONFIG_PATH

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = REPO_ROOT / "models"
LOGS_DIR = REPO_ROOT / "training_logs"
LOG_FILE = "training.log"
MODEL_FILE = "model.zip"
NORMALIZER_FILE = "vecnormalize.pkl"
METADATA_FILE = "metadata.json"
HISTORY_FILE = "validation_history.csv"
FOLDER_FORMAT = "%Y-%m-%d_%H-%M-%S"
CLIP_OBS = 10.0
DEVICE = "cpu"  # the policy is a small MLP; a GPU would not pay for the transfers

_INTEGER_MINIMUMS = {
    "max_episodes": 1,
    "patience": 1,
    "validation_frequency": 1,
    "min_episodes": 0,
    "random_seed": 0,
}
_HYPERPARAMETERS = ("learning_rate", "n_steps", "batch_size", "gamma", "ent_coef", "net_arch")

logger = logging.getLogger(__name__)


# Config


@dataclass(frozen=True)
class Hyperparameters:
    learning_rate: float
    n_steps: int
    batch_size: int
    gamma: float
    ent_coef: float
    net_arch: tuple[int, ...]


@dataclass(frozen=True)
class RLConfig:
    max_episodes: int
    patience: int
    validation_frequency: int
    min_episodes: int
    random_seed: int
    min_delta: float
    n_envs: int
    hyperparameters: Hyperparameters


def _integer(value: Any, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")  # noqa: TRY004
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {value}")
    return value


def _real(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    return float(value)


def _hyperparameter(name: str, value: Any) -> Any:
    key = f"rl_ppo.hyperparameters.{name}"
    if name in ("n_steps", "batch_size"):
        return _integer(value, key, 2)
    if name == "net_arch":
        if not isinstance(value, (list, tuple)) or not value:
            raise ValueError(f"{key} must be a non-empty list of positive integers, got {value!r}")
        return tuple(_integer(width, key, 1) for width in value)
    number = _real(value, key)
    if name == "learning_rate" and number <= 0:
        raise ValueError(f"{key} must be positive, got {number}")
    if name == "gamma" and not 0 < number <= 1:
        raise ValueError(f"{key} must be in (0, 1], got {number}")
    if name == "ent_coef" and number < 0:
        raise ValueError(f"{key} must not be negative, got {number}")
    return number


def _load_hyperparameters(section: Any, overrides: Mapping[str, Any]) -> Hyperparameters:
    if not isinstance(section, dict):
        raise ValueError("rl_ppo.hyperparameters must be a mapping")  # noqa: TRY004
    unknown = sorted(set(section) - set(_HYPERPARAMETERS))
    if unknown:
        raise ValueError(f"Unknown keys in rl_ppo.hyperparameters: {unknown}")
    resolved = {}
    for name in _HYPERPARAMETERS:
        bounds = section.get(name)
        if name in overrides:
            bounds = {"min": overrides[name], "max": overrides[name]}
        if not isinstance(bounds, dict) or set(bounds) != {"min", "max"}:
            raise ValueError(f"rl_ppo.hyperparameters.{name} must have exactly the keys 'min' and 'max'")
        low, high = _hyperparameter(name, bounds["min"]), _hyperparameter(name, bounds["max"])
        if low != high:
            raise ValueError(
                f"rl_ppo.hyperparameters.{name}: hyperparameter tuning is not implemented yet, "
                f"so min ({bounds['min']}) must equal max ({bounds['max']})"
            )
        resolved[name] = low
    return Hyperparameters(**resolved)


def load_rl_config(path: Path | str = SETTINGS_PATH, overrides: Mapping[str, Any] | None = None) -> RLConfig:
    """Read and validate the ``rl_ppo`` section.

    ``overrides`` replaces single values by name (an ``rl_ppo`` key or a hyperparameter name) before
    validation. The file is never written.
    """
    section = load_settings(path).get("rl_ppo")
    if not isinstance(section, dict):
        raise ValueError("Settings require an rl_ppo mapping")  # noqa: TRY004
    overrides = dict(overrides or {})
    keys = (*_INTEGER_MINIMUMS, "min_delta", "n_envs")
    unknown = sorted(set(overrides) - set(keys) - set(_HYPERPARAMETERS))
    if unknown:
        raise ValueError(f"Unknown rl_ppo overrides: {unknown}")
    section.update({key: value for key, value in overrides.items() if key in keys})
    missing = [key for key in (*keys, "hyperparameters") if key not in section]
    if missing:
        raise ValueError(f"rl_ppo is missing keys: {missing}")

    integers = {key: _integer(section[key], f"rl_ppo.{key}", low) for key, low in _INTEGER_MINIMUMS.items()}
    min_delta = _real(section["min_delta"], "rl_ppo.min_delta")
    if min_delta < 0:
        raise ValueError(f"rl_ppo.min_delta must not be negative, got {min_delta}")
    n_envs = section["n_envs"]
    n_envs = (os.cpu_count() or 1) if n_envs is None else _integer(n_envs, "rl_ppo.n_envs", 1)
    config = RLConfig(
        **integers,
        min_delta=min_delta,
        n_envs=n_envs,
        hyperparameters=_load_hyperparameters(section["hyperparameters"], overrides),
    )
    if config.min_episodes > config.max_episodes:
        logger.warning(
            "min_episodes (%d) exceeds max_episodes (%d): this run will never validate or save a model",
            config.min_episodes,
            config.max_episodes,
        )
    return config


# Environments and model


def _monitored(factory: Callable[[], gymnasium.Env]) -> Callable[[], Monitor]:
    return lambda: Monitor(factory())


def make_train_env(loader: DataLoader, config: RLConfig, settings_path: Path | str = SETTINGS_PATH) -> VecNormalize:
    """``config.n_envs`` bootstrap environments, normalising observations and rewards."""
    factories = [
        _monitored(make_env(loader, "train", sampler="bootstrap", settings_path=settings_path))
        for _ in range(config.n_envs)
    ]
    venv = DummyVecEnv(factories) if config.n_envs == 1 else SubprocVecEnv(factories)
    venv.seed(config.random_seed)
    return VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=CLIP_OBS, gamma=config.hyperparameters.gamma)


def make_val_env(loader: DataLoader, config: RLConfig, settings_path: Path | str = SETTINGS_PATH) -> VecNormalize:
    """The single validation episode, with frozen observation statistics and raw rewards."""
    venv = DummyVecEnv([make_env(loader, "val", settings_path=settings_path)])
    return VecNormalize(
        venv,
        training=False,
        norm_obs=True,
        norm_reward=False,
        clip_obs=CLIP_OBS,
        gamma=config.hyperparameters.gamma,
    )


def build_model(train_env: VecEnv, config: RLConfig, verbose: int = 0) -> PPO:
    params = config.hyperparameters
    set_random_seed(config.random_seed)
    return PPO(
        "MlpPolicy",
        train_env,
        seed=config.random_seed,
        device=DEVICE,
        verbose=verbose,
        learning_rate=params.learning_rate,
        n_steps=params.n_steps,
        batch_size=params.batch_size,
        gamma=params.gamma,
        ent_coef=params.ent_coef,
        policy_kwargs={"net_arch": {"pi": list(params.net_arch), "vf": list(params.net_arch)}},
    )


# Validation


@dataclass(frozen=True)
class ValidationResult:
    score: float  # the selection metric; higher is better
    excess_terminal_value: float
    final_value: float
    final_baseline_value: float
    total_reward: float
    n_rebalances: int
    total_taxes: float
    total_fees: float
    mean_target_equity_weight: float
    evaluated_at: datetime  # UTC, when the evaluation finished
    episodes: int  # training episodes completed at evaluation

    def to_dict(self) -> dict[str, Any]:
        """JSON-friendly fields, with ``evaluated_at`` in ISO 8601."""
        return {**asdict(self), "evaluated_at": self.evaluated_at.isoformat()}


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _policy_checksum(model: PPO) -> str:
    digest = hashlib.sha256()
    for name, tensor in model.policy.state_dict().items():
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def evaluate(model: PPO, val_env: VecEnv, episodes: int = 0) -> ValidationResult:
    """Run one deterministic episode in ``val_env``. Neither the policy nor the normaliser is updated."""
    checksum = _policy_checksum(model)
    observation = val_env.reset()
    rewards, steps = [], []
    done = False
    while not done:
        action, _ = model.predict(observation, deterministic=True)
        observation, reward, dones, infos = val_env.step(action)
        rewards.append(float(reward[0]))
        # The vec env resets itself on the last step, so the final values only exist in this info.
        steps.append(infos[0])
        done = bool(dones[0])
    if _policy_checksum(model) != checksum:
        raise RuntimeError("The policy weights changed during validation")

    final_value, final_baseline_value = steps[-1]["value"], steps[-1]["baseline_value"]
    excess = final_value / final_baseline_value - 1
    return ValidationResult(
        score=excess,  # change the selection metric here
        excess_terminal_value=excess,
        final_value=final_value,
        final_baseline_value=final_baseline_value,
        total_reward=sum(rewards),
        n_rebalances=sum(step["rebalanced"] for step in steps),
        total_taxes=sum(step["taxes"] for step in steps),
        total_fees=sum(step["fees"] for step in steps),
        mean_target_equity_weight=float(np.mean([step["target_equity_weight"] for step in steps])),
        evaluated_at=_utc_now(),
        episodes=episodes,
    )


def validate_policy(model: PPO, train_env: VecNormalize, val_env: VecNormalize, episodes: int = 0) -> ValidationResult:
    """Copy the training observation statistics into ``val_env``, then evaluate."""
    val_env.obs_rms = copy.deepcopy(train_env.obs_rms)
    return evaluate(model, val_env, episodes)


# Stopping logic


class EpisodeValidationCallback(BaseCallback):
    """Count training episodes, validate on schedule and decide when to stop. Does no I/O of its own.

    Validations are due at ``min_episodes``, ``min_episodes + validation_frequency`` and so on, plus a
    final one when ``max_episodes`` is reached. None runs below ``min_episodes``.

    ``validate(episodes)`` scores the current policy. ``on_improvement(result, history)`` is called
    whenever the score beats the best so far by more than ``min_delta``.
    """

    def __init__(
        self,
        config: RLConfig,
        validate: Callable[[int], ValidationResult],
        on_improvement: Callable[[ValidationResult, list[dict[str, Any]]], None] | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.validate = validate
        self.on_improvement = on_improvement
        self.episodes = 0
        self.next_validation_at = config.min_episodes
        self.best_score = -math.inf
        self.evaluations_without_improvement = 0
        self.history: list[dict[str, Any]] = []
        self.stop_reason: str | None = None

    def _on_step(self) -> bool:
        # Episodes only end by truncation after a fixed number of steps, so every done is one episode.
        self.episodes += int(np.sum(self.locals["dones"]))
        at_maximum = self.episodes >= self.config.max_episodes
        if self.episodes >= self.config.min_episodes and (self.episodes >= self.next_validation_at or at_maximum):
            self._run_validation()
        if at_maximum:
            self.stop_reason = "max_episodes"
        elif self.evaluations_without_improvement >= self.config.patience:
            self.stop_reason = "early_stopping"
        return self.stop_reason is None

    def _run_validation(self) -> None:
        result = self.validate(self.episodes)
        while self.next_validation_at <= self.episodes:
            self.next_validation_at += self.config.validation_frequency
        improved = result.score > self.best_score + self.config.min_delta
        if improved:
            self.best_score = result.score
            self.evaluations_without_improvement = 0
        else:
            self.evaluations_without_improvement += 1
        self.history.append(
            {
                **result.to_dict(),
                "timesteps": self.num_timesteps,
                "improved": improved,
                "best_score": self.best_score,
                "evaluations_without_improvement": self.evaluations_without_improvement,
            }
        )
        logger.info(
            "Validation at %d episodes: score %+.5f, best %+.5f, without improvement %d/%d",
            self.episodes,
            result.score,
            self.best_score,
            self.evaluations_without_improvement,
            self.config.patience,
        )
        if improved and self.on_improvement is not None:
            self.on_improvement(result, self.history)


# Saving and loading


def _git_state() -> dict[str, Any]:
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()

    try:
        return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def run_metadata(config: RLConfig, settings_path: Path | str = SETTINGS_PATH) -> dict[str, Any]:
    """The facts about a run that stay the same for every model it saves."""
    return {
        "config": asdict(config),
        "device": DEVICE,
        "git": _git_state(),
        "settings": load_settings(settings_path),
        "scoring_config": load_settings(SCORING_CONFIG_PATH),
        "data_loader_config": load_settings(DATA_CONFIG_PATH),
        "versions": {
            "stable_baselines3": stable_baselines3.__version__,
            "torch": torch.__version__,
            "gymnasium": gymnasium.__version__,
            "numpy": np.__version__,
        },
    }


def _create_folder(parent: Path, timestamp: datetime) -> Path:
    """Create ``parent/{UTC time}``, adding ``_1``, ``_2``, ... rather than reusing a folder."""
    parent.mkdir(parents=True, exist_ok=True)
    name = timestamp.astimezone(UTC).strftime(FOLDER_FORMAT)
    folder, suffix = parent / name, 0
    while True:
        try:
            folder.mkdir(exist_ok=False)
        except FileExistsError:
            suffix += 1
            folder = parent / f"{name}_{suffix}"
        else:
            return folder


class BestModelSaver:
    """Keep exactly one folder per run, holding the best model saved so far.

    Only folders created by this instance are ever deleted.
    """

    def __init__(self, models_dir: Path | str, run_info: Mapping[str, Any]) -> None:
        self.models_dir = Path(models_dir)
        self.run_info = dict(run_info)
        self.path: Path | None = None
        self.best: ValidationResult | None = None
        self._metadata: dict[str, Any] = {}

    def save(self, model: PPO, train_env: VecNormalize, result: ValidationResult, history: list[dict[str, Any]]) -> Path:
        """Write the new best model, then delete the previous one."""
        folder = _create_folder(self.models_dir, result.evaluated_at)
        metadata = {
            "evaluated_at": result.evaluated_at.isoformat(),
            "episodes": result.episodes,
            "timesteps": model.num_timesteps,
            "validation": result.to_dict(),
            "stop_reason": None,
            **self.run_info,
        }
        try:
            model.policy.set_training_mode(False)
            model.save(folder / MODEL_FILE)
            train_env.save(str(folder / NORMALIZER_FILE))
            self._write(folder, metadata, history)
        except BaseException:  # including Ctrl+C: never leave a half-written folder behind
            shutil.rmtree(folder, ignore_errors=True)
            raise
        previous = self.path
        self.path, self.best, self._metadata = folder, result, metadata
        if previous is not None:
            shutil.rmtree(previous)
        logger.info("Saved best model to %s", folder)
        return folder

    def finalize(self, stop_reason: str, history: list[dict[str, Any]]) -> None:
        """Record why the run ended and the full validation history. Does nothing if nothing was saved."""
        if self.path is None:
            return
        self._metadata["stop_reason"] = stop_reason
        self._write(self.path, self._metadata, history)

    @staticmethod
    def _write(folder: Path, metadata: Mapping[str, Any], history: list[dict[str, Any]]) -> None:
        (folder / METADATA_FILE).write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
        with (folder / HISTORY_FILE).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)


class _SpacesOnlyEnv(gymnasium.Env):
    """Stands in for a real environment when a normaliser is loaded just to normalise observations."""

    def __init__(self, observation_space: gymnasium.Space, action_space: gymnasium.Space) -> None:
        self.observation_space = observation_space
        self.action_space = action_space

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        raise RuntimeError("Pass an environment to load_frozen to run episodes")

    def step(self, action: Any):
        raise RuntimeError("Pass an environment to load_frozen to run episodes")


def load_frozen(path: Path | str, venv: VecEnv | None = None) -> tuple[PPO, VecNormalize]:
    """Load a saved folder for inference: the model and its frozen normaliser.

    With ``venv`` (an unnormalised vec env) the normaliser wraps it and can run episodes. Without it,
    use ``normalizer.normalize_obs(raw_observation)`` before ``model.predict(..., deterministic=True)``.
    The normaliser file is a pickle, so only load folders you trust.
    """
    folder = Path(path)
    for name in (MODEL_FILE, NORMALIZER_FILE):
        if not (folder / name).is_file():
            raise FileNotFoundError(f"Saved model folder {folder} has no {name}")
    model = PPO.load(folder / MODEL_FILE, device=DEVICE)
    model.policy.set_training_mode(False)
    if venv is None:
        venv = DummyVecEnv([lambda: _SpacesOnlyEnv(model.observation_space, model.action_space)])
    normalizer = VecNormalize.load(str(folder / NORMALIZER_FILE), venv)
    normalizer.training = False
    normalizer.norm_reward = False
    return model, normalizer


# Training log


class TrainingLog:
    """``logs_dir/{UTC run start}/training.log``, with one line per validation run.

    ``elapsed_seconds`` is measured from the previous line, or from the creation of the log for the first.
    """

    def __init__(self, logs_dir: Path | str) -> None:
        self._last = time.perf_counter()
        self.path = _create_folder(Path(logs_dir), _utc_now()) / LOG_FILE
        self.path.touch()

    def record(self, score: float) -> None:
        now = time.perf_counter()
        # Reopened for every line, so the file is up to date while training is still running.
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(f"validation_score={score:+.6f} elapsed_seconds={now - self._last:.2f}\n")
        self._last = now


# Training


@dataclass(frozen=True)
class TrainResult:
    path: Path
    best: ValidationResult
    stop_reason: str


def train(
    settings_path: Path | str = SETTINGS_PATH,
    models_dir: Path | str = MODELS_DIR,
    loader: DataLoader | None = None,
    overrides: Mapping[str, Any] | None = None,
    verbose: int = 0,
    logs_dir: Path | str = LOGS_DIR,
) -> TrainResult | None:
    """Train until early stopping or ``max_episodes``. Returns ``None`` if no model was saved.

    Ctrl+C ends the run cleanly and keeps the best model saved so far.
    """
    config = load_rl_config(settings_path, overrides)
    training_log = TrainingLog(logs_dir)
    logger.info("Starting PPO training with %s", config)
    logger.info("Logging validation runs to %s", training_log.path)
    if loader is None:
        baseline = load_settings(settings_path)["baseline"]
        loader = DataLoader((baseline["us_equities_ticker"], baseline["us_bonds_ticker"]))
    saver = BestModelSaver(models_dir, run_metadata(config, settings_path))

    train_env = make_train_env(loader, config, settings_path)
    try:
        val_env = make_val_env(loader, config, settings_path)
        model = build_model(train_env, config, verbose)

        def validate(episodes: int) -> ValidationResult:
            result = validate_policy(model, train_env, val_env, episodes)
            training_log.record(result.score)
            return result

        callback = EpisodeValidationCallback(
            config,
            validate=validate,
            on_improvement=lambda result, history: saver.save(model, train_env, result, history),
        )
        # An upper bound with slack: the callback counts episodes and always stops training first.
        total_timesteps = (config.max_episodes + config.n_envs) * DEFAULT_EPISODE_MONTHS
        started = time.perf_counter()
        try:
            model.learn(total_timesteps=total_timesteps, callback=callback)
            stop_reason = callback.stop_reason or "total_timesteps"
        except KeyboardInterrupt:
            stop_reason = "interrupted"
        elapsed = time.perf_counter() - started
    finally:
        # After Ctrl+C the worker processes may already be gone, which makes close() fail.
        with contextlib.suppress(EOFError, OSError):
            train_env.close()

    saver.finalize(stop_reason, callback.history)
    logger.info(
        "Stopped (%s) after %d episodes and %d steps in %.1f s (%.0f steps/s)",
        stop_reason,
        callback.episodes,
        model.num_timesteps,
        elapsed,
        model.num_timesteps / elapsed,
    )
    if saver.path is None:
        logger.info("No model was saved")
        return None
    logger.info("Best validation score %+.5f; model saved to %s", saver.best.score, saver.path)
    return TrainResult(saver.path, saver.best, stop_reason)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train the PPO rebalancing agent.")
    for flag in ("--max-episodes", "--min-episodes", "--validation-frequency", "--patience", "--n-envs", "--random-seed"):
        parser.add_argument(flag, type=int, help="override the value in strategies/settings.yaml")
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR, help="where to save the model")
    parser.add_argument("--logs-dir", type=Path, default=LOGS_DIR, help="where to write the training log")
    parser.add_argument("--verbose", action="store_true", help="also print Stable-Baselines3's training log")
    args = vars(parser.parse_args(argv))
    models_dir, logs_dir = args.pop("models_dir"), args.pop("logs_dir")
    verbose = int(args.pop("verbose"))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    train(
        models_dir=models_dir,
        overrides={key: value for key, value in args.items() if value is not None},
        verbose=verbose,
        logs_dir=logs_dir,
    )


if __name__ == "__main__":
    main()
