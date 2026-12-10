import copy
import csv
import json
import logging
import os
import re
from datetime import UTC, datetime, timedelta, timezone

import numpy as np
import pytest
import yaml
from stable_baselines3.common.vec_env import DummyVecEnv

from strategies import rl_ppo
from strategies.baseline import SETTINGS_PATH, load_settings
from strategies.rl_ppo import (
    BestModelSaver,
    EpisodeValidationCallback,
    Hyperparameters,
    TrainingLog,
    ValidationResult,
    build_model,
    evaluate,
    load_frozen,
    load_rl_config,
    make_train_env,
    make_val_env,
    run_metadata,
    train,
    validate_policy,
)
from utils.portfolio_env.gym_env import make_env

SMALL = {"n_envs": 1, "n_steps": 8, "batch_size": 4}
SAVED_FILES = {"model.zip", "vecnormalize.pkl", "metadata.json", "validation_history.csv"}
NOON = datetime(2026, 1, 2, 12, 34, 56, tzinfo=UTC)


def config_with(**overrides):
    return load_rl_config(SETTINGS_PATH, {"n_envs": 1, **overrides})


def write_settings(directory, change):
    """A copy of the shipped settings with ``change`` applied to its ``rl_ppo`` section."""
    settings = load_settings(SETTINGS_PATH)
    change(settings["rl_ppo"])
    path = directory / "settings.yaml"
    path.write_text(yaml.safe_dump(settings), encoding="utf-8")
    return path


def stub_result(score, episodes, evaluated_at=NOON):
    return ValidationResult(
        score=score,
        excess_terminal_value=score,
        final_value=1.0,
        final_baseline_value=1.0,
        total_reward=0.0,
        n_rebalances=0,
        total_taxes=0.0,
        total_fees=0.0,
        mean_target_equity_weight=0.5,
        evaluated_at=evaluated_at,
        episodes=episodes,
    )


class StubValidator:
    """Returns the given scores in order (then keeps improving) and records when it was called."""

    def __init__(self, scores=()):
        self.scores = list(scores)
        self.calls = []

    def __call__(self, episodes):
        index = len(self.calls)
        self.calls.append(episodes)
        score = self.scores[index] if index < len(self.scores) else float(index + 100)
        return stub_result(score, episodes)


def drive(callback, dones=(1,), max_steps=1000):
    """Feed the same ``dones`` to the callback until it asks to stop. Returns the number of steps."""
    for step in range(1, max_steps + 1):
        callback.locals = {"dones": np.array(dones)}
        if not callback._on_step():
            return step
    raise AssertionError("the callback never stopped training")


@pytest.fixture(scope="module")
def setup(loader):
    """An untrained model with a normaliser that has seen some training data."""
    config = config_with(**SMALL)
    train_env = make_train_env(loader, config)
    val_env = make_val_env(loader, config)
    model = build_model(train_env, config)
    train_env.reset()
    for _ in range(20):
        train_env.step(np.array([train_env.action_space.sample()]))
    yield config, model, train_env, val_env
    train_env.close()


# 1. Config


def test_shipped_config_parses_with_sb3_default_hyperparameters():
    config = load_rl_config()
    assert config.hyperparameters == Hyperparameters(
        learning_rate=3e-4, n_steps=2048, batch_size=64, gamma=0.99, ent_coef=0.0, net_arch=(64, 64)
    )


@pytest.mark.parametrize("key", ["max_episodes", "patience", "validation_frequency", "min_episodes", "random_seed"])
@pytest.mark.parametrize("value", [True, 1.5, "10", None, -1])
def test_bad_integer_settings_raise(tmp_path, key, value):
    path = write_settings(tmp_path, lambda section: section.update({key: value}))
    with pytest.raises(ValueError, match=key):
        load_rl_config(path)


@pytest.mark.parametrize("key", ["max_episodes", "patience", "validation_frequency"])
def test_zero_is_rejected_where_at_least_one_is_needed(key):
    with pytest.raises(ValueError, match=key):
        config_with(**{key: 0})


@pytest.mark.parametrize("value", [True, "0", None, -0.1, float("inf"), float("nan")])
def test_bad_min_delta_raises(value):
    with pytest.raises(ValueError, match="min_delta"):
        config_with(min_delta=value)


@pytest.mark.parametrize("value", [True, 0, -2, 1.5, "4"])
def test_bad_n_envs_raises(value):
    with pytest.raises(ValueError, match="n_envs"):
        config_with(n_envs=value)


def test_null_n_envs_resolves_to_the_cpu_count(tmp_path):
    path = write_settings(tmp_path, lambda section: section.update(n_envs=None))
    assert load_rl_config(path).n_envs == os.cpu_count()


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("learning_rate", 0),
        ("learning_rate", "3e-4"),
        ("n_steps", 1),
        ("n_steps", 8.0),
        ("batch_size", True),
        ("gamma", 0),
        ("gamma", 1.01),
        ("ent_coef", -0.1),
        ("net_arch", []),
        ("net_arch", [64, 0]),
        ("net_arch", 64),
    ],
)
def test_bad_hyperparameters_raise(name, value):
    with pytest.raises(ValueError, match=name):
        config_with(**{name: value})


@pytest.mark.parametrize(
    ("name", "bounds"),
    [("gamma", {"min": 0.9, "max": 0.99}), ("net_arch", {"min": [64], "max": [64, 64]})],
)
def test_a_hyperparameter_range_is_not_silently_collapsed(tmp_path, name, bounds):
    path = write_settings(tmp_path, lambda section: section["hyperparameters"].update({name: bounds}))
    with pytest.raises(ValueError, match=f"{name}.*tuning is not implemented yet"):
        load_rl_config(path)


@pytest.mark.parametrize("bounds", [{"min": 0.99}, {"max": 0.99}, 0.99, None])
def test_hyperparameters_need_both_bounds(tmp_path, bounds):
    path = write_settings(tmp_path, lambda section: section["hyperparameters"].update(gamma=bounds))
    with pytest.raises(ValueError, match="gamma"):
        load_rl_config(path)


@pytest.mark.parametrize("key", ["max_episodes", "min_delta", "n_envs", "hyperparameters"])
def test_missing_key_raises(tmp_path, key):
    path = write_settings(tmp_path, lambda section: section.pop(key))
    with pytest.raises(ValueError, match=key):
        load_rl_config(path)


def test_unknown_override_raises():
    with pytest.raises(ValueError, match="max_episode"):
        config_with(max_episode=3)


def test_min_episodes_above_max_episodes_loads_with_a_warning(caplog):
    with caplog.at_level(logging.WARNING):
        config = config_with(min_episodes=50, max_episodes=20)
    assert (config.min_episodes, config.max_episodes) == (50, 20)
    assert "never validate" in caplog.text


def test_overrides_do_not_write_to_the_file():
    before = SETTINGS_PATH.read_bytes()
    assert config_with(max_episodes=3, n_steps=16).hyperparameters.n_steps == 16
    assert SETTINGS_PATH.read_bytes() == before


# 2. Schedule


def test_validation_runs_on_the_schedule():
    validator = StubValidator()
    drive(EpisodeValidationCallback(config_with(min_episodes=10, validation_frequency=5, max_episodes=32), validator))
    assert validator.calls == [10, 15, 20, 25, 30, 32]


def test_several_episodes_per_step_trigger_each_mark_once():
    validator = StubValidator()
    config = config_with(min_episodes=10, validation_frequency=5, max_episodes=32)
    drive(EpisodeValidationCallback(config, validator), dones=(1, 1, 1, 1))
    # The first step at or past each mark 10, 15, 20, 25, 30; then the final one.
    assert validator.calls == [12, 16, 20, 28, 32]


def test_a_step_that_passes_several_marks_validates_once():
    validator = StubValidator()
    config = config_with(min_episodes=2, validation_frequency=1, max_episodes=12)
    drive(EpisodeValidationCallback(config, validator), dones=(1, 1, 1, 1))
    assert validator.calls == [4, 8, 12]


def test_steps_without_a_finished_episode_do_nothing():
    validator = StubValidator()
    callback = EpisodeValidationCallback(config_with(min_episodes=1), validator)
    callback.locals = {"dones": np.array([False, False])}
    assert callback._on_step()
    assert callback.episodes == 0
    assert validator.calls == []


# 3. No validation below min_episodes


def test_no_validation_below_min_episodes(tmp_path):
    validator = StubValidator()
    saved = []
    callback = EpisodeValidationCallback(
        config_with(min_episodes=50, max_episodes=20), validator, lambda *args: saved.append(args)
    )
    assert drive(callback) == 20
    assert callback.stop_reason == "max_episodes"
    assert validator.calls == []
    assert saved == []


# 4. Early stopping


def test_early_stopping_after_patience_evaluations_without_improvement():
    validator = StubValidator([1, 2, 2, 2])
    config = config_with(min_episodes=1, validation_frequency=1, patience=2, max_episodes=100)
    callback = EpisodeValidationCallback(config, validator)
    drive(callback)
    assert len(validator.calls) == 4
    assert callback.stop_reason == "early_stopping"
    assert callback.best_score == 2
    assert [record["improved"] for record in callback.history] == [True, True, False, False]


def test_steady_improvement_runs_to_max_episodes():
    validator = StubValidator()
    config = config_with(min_episodes=1, validation_frequency=1, patience=2, max_episodes=30)
    callback = EpisodeValidationCallback(config, validator)
    drive(callback)
    assert callback.stop_reason == "max_episodes"
    assert len(validator.calls) == 30


def test_a_gain_no_larger_than_min_delta_does_not_reset_patience():
    validator = StubValidator([1.0, 1.25, 1.5])  # the second gain is exactly min_delta over the best
    config = config_with(min_episodes=1, validation_frequency=1, patience=2, min_delta=0.5, max_episodes=100)
    callback = EpisodeValidationCallback(config, validator)
    drive(callback)
    assert len(validator.calls) == 3
    assert callback.stop_reason == "early_stopping"
    assert callback.best_score == 1.0


def test_on_improvement_is_called_only_for_improvements():
    improvements = []
    config = config_with(min_episodes=1, validation_frequency=1, patience=2, max_episodes=100)
    callback = EpisodeValidationCallback(
        config, StubValidator([1, 3, 2, 2]), lambda result, history: improvements.append((result.score, len(history)))
    )
    drive(callback)
    assert improvements == [(1, 1), (3, 2)]


# 5. Max episodes


@pytest.mark.parametrize(
    ("max_episodes", "expected_calls"),
    [(23, [10, 15, 20, 23]), (20, [10, 15, 20]), (10, [10])],
    ids=["between marks", "on a mark", "on the first mark"],
)
def test_max_episodes_stops_after_exactly_one_final_validation(max_episodes, expected_calls):
    validator = StubValidator()
    config = config_with(min_episodes=10, validation_frequency=5, max_episodes=max_episodes)
    callback = EpisodeValidationCallback(config, validator)
    assert drive(callback) == max_episodes
    assert validator.calls == expected_calls
    assert callback.stop_reason == "max_episodes"


# 6. Saving


def save_through_callback(setup, saver, scores, times):
    """Run the stopping logic with stub scores, saving real model files on each improvement."""
    _, model, train_env, _ = setup
    results = iter(zip(scores, times, strict=True))

    def validate(episodes):
        score, evaluated_at = next(results)
        return stub_result(score, episodes, evaluated_at)

    config = config_with(min_episodes=1, validation_frequency=1, patience=100, max_episodes=len(scores))
    callback = EpisodeValidationCallback(config, validate, lambda result, history: saver.save(model, train_env, result, history))
    drive(callback)
    saver.finalize(callback.stop_reason, callback.history)
    return callback


def test_saved_folder_contents(setup, tmp_path, monkeypatch):
    config, model, train_env, val_env = setup
    local_time = NOON.astimezone(timezone(timedelta(hours=8)))
    monkeypatch.setattr(rl_ppo, "_utc_now", lambda: local_time)
    result = validate_policy(model, train_env, val_env, episodes=7)
    saver = BestModelSaver(tmp_path, run_metadata(config))
    callback = EpisodeValidationCallback(config_with(min_episodes=0, max_episodes=1), lambda episodes: result)
    drive(callback)
    folder = saver.save(model, train_env, result, callback.history)
    saver.finalize("max_episodes", callback.history)

    assert folder.name == "2026-01-02_12-34-56"  # UTC, whatever offset the clock reports
    assert {path.name for path in folder.iterdir()} == SAVED_FILES
    metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    evaluated_at = datetime.fromisoformat(metadata["evaluated_at"])
    assert evaluated_at == NOON
    assert evaluated_at.utcoffset() is not None
    assert metadata["episodes"] == 7
    assert metadata["stop_reason"] == "max_episodes"
    assert metadata["device"] == "cpu"
    assert metadata["validation"]["score"] == result.score
    assert metadata["config"]["n_envs"] == 1
    assert metadata["config"]["hyperparameters"]["net_arch"] == [64, 64]
    assert set(metadata["git"]) == {"commit", "dirty"}
    assert metadata["settings"] == load_settings(SETTINGS_PATH)
    assert "periods" in metadata["data_loader_config"]
    assert metadata["scoring_config"]
    assert set(metadata["versions"]) == {"stable_baselines3", "torch", "gymnasium", "numpy"}


def test_default_clock_is_utc():
    assert rl_ppo._utc_now().utcoffset() == timedelta(0)


def test_a_name_collision_gets_a_suffix(setup, tmp_path):
    for name in ("2026-01-02_12-34-56", "2026-01-02_12-34-56_1"):
        (tmp_path / name).mkdir()
    saver = BestModelSaver(tmp_path, {})
    save_through_callback(setup, saver, [1.0], [NOON])
    assert saver.path.name == "2026-01-02_12-34-56_2"
    assert list((tmp_path / "2026-01-02_12-34-56").iterdir()) == []


def test_only_the_best_model_of_the_run_is_kept(setup, tmp_path):
    other_run = tmp_path / "2020-01-01_00-00-00"
    other_run.mkdir()
    (other_run / "model.zip").write_text("another run")
    saver = BestModelSaver(tmp_path, {})
    times = [NOON + timedelta(minutes=minute) for minute in range(4)]
    save_through_callback(setup, saver, [1.0, 2.0, 3.0, 0.0], times)

    assert sorted(path.name for path in tmp_path.iterdir()) == [other_run.name, "2026-01-02_12-36-56"]
    assert (other_run / "model.zip").read_text() == "another run"
    metadata = json.loads((saver.path / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["validation"]["score"] == 3.0
    assert datetime.fromisoformat(metadata["evaluated_at"]) == times[2]
    # The history covers the whole run, including the evaluation after the best one.
    with (saver.path / "validation_history.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [float(row["score"]) for row in rows] == [1.0, 2.0, 3.0, 0.0]


def test_a_failed_save_keeps_the_previous_best(setup, tmp_path, monkeypatch):
    _, model, train_env, _ = setup
    saver = BestModelSaver(tmp_path, {})
    save_through_callback(setup, saver, [1.0], [NOON])
    first = saver.path

    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(model, "save", interrupted)
    later = NOON + timedelta(minutes=1)
    with pytest.raises(KeyboardInterrupt):
        saver.save(model, train_env, stub_result(2.0, 2, later), [{"score": 2.0}])
    assert list(tmp_path.iterdir()) == [first]
    assert saver.path == first


def test_finalize_without_a_save_writes_nothing(tmp_path):
    BestModelSaver(tmp_path / "models", {}).finalize("interrupted", [])
    assert not (tmp_path / "models").exists()


# 7. Frozen round trip


def test_evaluate_runs_the_whole_episode_without_changing_the_policy(setup, loader):
    _, model, train_env, val_env = setup
    before = copy.deepcopy(model.policy.state_dict())
    result = validate_policy(model, train_env, val_env, episodes=3)
    for name, tensor in model.policy.state_dict().items():
        assert (tensor == before[name]).all(), name
    assert result.score == result.excess_terminal_value
    assert result.excess_terminal_value == pytest.approx(result.final_value / result.final_baseline_value - 1)
    assert result.episodes == 3
    assert 0 <= result.mean_target_equity_weight <= 1

    # The final values are those of the episode's last month, not of the automatic reset after it.
    env = make_env(loader, "val")()
    observation, _ = env.reset()
    done, total_reward, rebalances = False, 0.0, 0
    while not done:
        action, _ = model.predict(val_env.normalize_obs(observation), deterministic=True)
        observation, reward, _, done, info = env.step(action)
        total_reward += reward
        rebalances += info["rebalanced"]
    assert result.final_value == pytest.approx(info["value"])
    assert result.final_baseline_value == pytest.approx(info["baseline_value"])
    assert result.total_reward == pytest.approx(total_reward, rel=1e-5)  # vec envs report float32 rewards
    assert result.n_rebalances == rebalances


def test_load_frozen_reproduces_the_model(setup, loader, tmp_path):
    _, model, train_env, val_env = setup
    expected = validate_policy(model, train_env, val_env)
    saver = BestModelSaver(tmp_path, {})
    folder = saver.save(model, train_env, expected, [{"score": expected.score}])
    loaded, normalizer = load_frozen(folder)
    assert normalizer.training is False
    assert normalizer.norm_reward is False
    assert loaded.policy.training is False

    raw = DummyVecEnv([make_env(loader, "val")])
    observation, done = raw.reset(), False
    while not done:
        action, _ = model.predict(val_env.normalize_obs(observation), deterministic=True)
        reloaded, _ = loaded.predict(normalizer.normalize_obs(observation), deterministic=True)
        np.testing.assert_array_equal(action, reloaded)
        observation, _, dones, _ = raw.step(action)
        done = dones[0]

    loaded, normalizer = load_frozen(folder, DummyVecEnv([make_env(loader, "val")]))
    assert evaluate(loaded, normalizer).score == expected.score


def test_load_frozen_on_a_missing_folder_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_frozen(tmp_path / "nothing")


# 8. Frozen normalisation during validation


def test_validation_uses_frozen_copies_of_the_training_statistics(setup):
    _, model, train_env, val_env = setup
    before = copy.deepcopy(train_env.obs_rms)
    returns_before = copy.deepcopy(train_env.ret_rms)
    validate_policy(model, train_env, val_env)

    assert val_env.training is False
    assert val_env.norm_reward is False
    assert val_env.obs_rms is not train_env.obs_rms
    for stats in (val_env.obs_rms, train_env.obs_rms):
        np.testing.assert_array_equal(stats.mean, before.mean)
        np.testing.assert_array_equal(stats.var, before.var)
        assert stats.count == before.count
    assert train_env.ret_rms.count == returns_before.count


# Training log


def test_log_folder_is_named_after_the_utc_start_time(tmp_path, monkeypatch):
    local_time = NOON.astimezone(timezone(timedelta(hours=8)))
    monkeypatch.setattr(rl_ppo, "_utc_now", lambda: local_time)
    log = TrainingLog(tmp_path / "logs")
    assert log.path == tmp_path / "logs" / "2026-01-02_12-34-56" / "training.log"
    assert log.path.read_text(encoding="utf-8") == ""


def test_runs_starting_in_the_same_second_get_separate_logs(tmp_path, monkeypatch):
    monkeypatch.setattr(rl_ppo, "_utc_now", lambda: NOON)
    assert TrainingLog(tmp_path).path != TrainingLog(tmp_path).path


def test_log_records_the_score_and_the_time_since_the_previous_validation(tmp_path, monkeypatch):
    clock = iter([100.0, 112.5, 142.5])  # start, first validation, second validation
    monkeypatch.setattr(rl_ppo.time, "perf_counter", lambda: next(clock))
    log = TrainingLog(tmp_path)
    log.record(-0.25)
    log.record(0.5)
    assert log.path.read_text(encoding="utf-8").splitlines() == [
        "validation_score=-0.250000 elapsed_seconds=12.50",
        "validation_score=+0.500000 elapsed_seconds=30.00",
    ]


# Interruption, through the real training loop


def interrupt_on_validation(monkeypatch, number):
    calls = []
    real = rl_ppo.validate_policy

    def validate(*args):
        calls.append(args)
        if len(calls) == number:
            raise KeyboardInterrupt
        return real(*args)

    monkeypatch.setattr(rl_ppo, "validate_policy", validate)


def test_interrupt_after_a_validation_keeps_the_best_model(loader, tmp_path, monkeypatch):
    interrupt_on_validation(monkeypatch, 2)
    outcome = train(
        models_dir=tmp_path / "models",
        logs_dir=tmp_path / "logs",
        loader=loader,
        overrides={**SMALL, "n_steps": 64, "min_episodes": 1, "validation_frequency": 1, "max_episodes": 5},
    )
    assert outcome.stop_reason == "interrupted"
    assert list((tmp_path / "models").iterdir()) == [outcome.path]
    # Only the validation that completed is logged.
    (log,) = (tmp_path / "logs").glob("*/training.log")
    (line,) = log.read_text(encoding="utf-8").splitlines()
    assert line.startswith(f"validation_score={outcome.best.score:+.6f} elapsed_seconds=")
    metadata = json.loads((outcome.path / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["stop_reason"] == "interrupted"


def test_interrupt_before_any_validation_saves_nothing(loader, tmp_path, monkeypatch):
    interrupt_on_validation(monkeypatch, 1)
    outcome = train(
        models_dir=tmp_path / "models",
        logs_dir=tmp_path / "logs",
        loader=loader,
        overrides={**SMALL, "n_steps": 64, "min_episodes": 1, "max_episodes": 5},
    )
    assert outcome is None
    assert not (tmp_path / "models").exists()
    # The log is created when training starts, before any validation.
    (log,) = (tmp_path / "logs").glob("*/training.log")
    assert log.read_text(encoding="utf-8") == ""


# 9. End to end


@pytest.mark.slow
def test_train_end_to_end(loader, tmp_path):
    outcome = train(
        models_dir=tmp_path / "models",
        logs_dir=tmp_path / "logs",
        loader=loader,
        overrides={
            "max_episodes": 6,
            "min_episodes": 2,
            "validation_frequency": 2,
            "patience": 1,
            "n_envs": 2,
            "n_steps": 120,
            "batch_size": 60,
        },
    )
    assert outcome.stop_reason in ("early_stopping", "max_episodes")
    assert list((tmp_path / "models").iterdir()) == [outcome.path]
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}(_\d+)?", outcome.path.name)
    assert {path.name for path in outcome.path.iterdir()} == SAVED_FILES
    model, normalizer = load_frozen(outcome.path, DummyVecEnv([make_env(loader, "val")]))
    assert evaluate(model, normalizer).score == pytest.approx(outcome.best.score)
