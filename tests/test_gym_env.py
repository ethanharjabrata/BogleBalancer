import warnings

import gymnasium
import numpy as np
import pytest
import yaml
from gymnasium.utils.env_checker import check_env as gymnasium_check_env
from stable_baselines3.common.env_checker import check_env as sb3_check_env
from test_data_loader import PERIODS, make_loader

from strategies.baseline import DRAG_SETTINGS_PATH, SETTINGS_PATH
from utils.portfolio_env.gym_env import BogleBalancerEnv, decode_action, make_env
from utils.portfolio_env.portfolio_env import (
    STATE_FEATURES,
    WARMUP_MONTHS,
    PortfolioEnv,
)
from utils.scoring_funcs.scoring_funcs import CONFIG_PATH as SCORING_CONFIG_PATH

EPISODE = 24  # short training episodes keep the tests quick; the length is a constructor argument


@pytest.fixture(scope="module")
def loader(tmp_path_factory):
    return make_loader(tmp_path_factory.mktemp("loader"))


def split_months(mode):
    return 12 * (PERIODS[f"{mode}_year_end"] - PERIODS[f"{mode}_year_start"] + 1)


def make(loader, mode, **kwargs):
    if mode == "train":
        kwargs.setdefault("episode_months", EPISODE)
    return BogleBalancerEnv(loader, mode, **kwargs)


def run(env, actions, seed=7):
    observation, info = env.reset(seed=seed)
    trace = [(observation.copy(), 0.0, info["value"])]
    for action in actions:
        observation, reward, terminated, truncated, info = env.step(action)
        trace.append((observation.copy(), reward, info["value"]))
        if terminated or truncated:
            break
    return trace


def random_actions(n, seed=0):
    return np.random.default_rng(seed).uniform(-1, 1, size=(n, 2)).astype(np.float32)


# 1-2. Environment checkers


@pytest.mark.parametrize("mode", ["train", "val", "test"])
def test_gymnasium_check_env(loader, mode):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # Allowed: the spec's features have no natural upper bound (volatility, months since rebalance,
        # IRR), so the observation space has infinite highs on purpose.
        warnings.filterwarnings("ignore", message=".*observation space maximum value is infinity.*")
        gymnasium_check_env(make(loader, mode), skip_render_check=True)


@pytest.mark.parametrize("mode", ["train", "val", "test"])
def test_sb3_check_env(loader, mode):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # Same justification as above: infinite observation highs are intended.
        warnings.filterwarnings("ignore", message=".*observation space maximum value is infinity.*")
        sb3_check_env(make(loader, mode), warn=True)


def test_spaces(loader):
    env = make(loader, "val")
    assert env.observation_space.shape == (len(STATE_FEATURES),)
    assert env.observation_space.dtype == np.float32
    assert env.action_space.dtype == np.float32
    np.testing.assert_array_equal(env.action_space.low, [-1, -1])
    np.testing.assert_array_equal(env.action_space.high, [1, 1])


# 3. Determinism


def test_reset_seed_reproduces_the_trajectory(loader):
    actions = random_actions(EPISODE)
    env = make(loader, "train")
    first, second = run(env, actions, seed=7), run(env, actions, seed=7)
    assert len(first) == len(second)
    for (obs_a, rew_a, val_a), (obs_b, rew_b, val_b) in zip(first, second, strict=True):
        np.testing.assert_array_equal(obs_a, obs_b)
        assert (rew_a, val_a) == (rew_b, val_b)


def test_different_seeds_give_different_train_paths(loader):
    env = make(loader, "train")
    env.reset(seed=7)
    path_a = env.source_dates
    env.reset(seed=8)
    assert not path_a.equals(env.source_dates)


def test_unseeded_reset_continues_the_random_stream(loader):
    env = make(loader, "train")
    env.reset(seed=7)
    path_a = env.source_dates
    env.reset()
    assert not path_a.equals(env.source_dates)


@pytest.mark.parametrize("mode", ["val", "test"])
def test_seed_has_no_effect_in_evaluation(loader, mode):
    env = make(loader, mode)
    actions = random_actions(split_months(mode))
    first, second = run(env, actions, seed=1), run(env, actions, seed=99)
    for (obs_a, rew_a, val_a), (obs_b, rew_b, val_b) in zip(first, second, strict=True):
        np.testing.assert_array_equal(obs_a, obs_b)
        assert (rew_a, val_a) == (rew_b, val_b)


# 4. Episode lengths


@pytest.mark.parametrize(
    ("mode", "kwargs", "expected"),
    [("train", {"episode_months": 18}, 18), ("val", {}, split_months("val")), ("test", {}, split_months("test"))],
)
@pytest.mark.parametrize("sampler", ["bootstrap", "synthetic"])
def test_episode_length_and_truncation(loader, mode, kwargs, expected, sampler):
    env = BogleBalancerEnv(loader, mode, sampler=sampler, **kwargs)
    env.reset(seed=0)
    steps = 0
    while True:
        _, _, terminated, truncated, _ = env.step(np.array([0.0, 1.0], dtype=np.float32))
        steps += 1
        assert terminated is False
        if truncated:
            break
        assert steps < expected
    assert steps == expected


def test_episode_dates_match_the_episode(loader):
    env = make(loader, "val")
    assert env.episode_dates is not None
    assert len(env.episode_dates) == split_months("val")
    assert env.episode_dates[0].year == PERIODS["val_year_start"]
    assert env.episode_dates[0].month == 1


def test_episode_months_validation(loader):
    for bad in (0, -3, 1.5, True):
        with pytest.raises(ValueError, match="episode_months"):
            BogleBalancerEnv(loader, "train", episode_months=bad)
    for mode in ("val", "test"):
        with pytest.raises(ValueError, match="episode_months"):
            BogleBalancerEnv(loader, mode, episode_months=60)


def test_constructor_rejects_bad_arguments(loader):
    with pytest.raises(TypeError):
        BogleBalancerEnv(loader.training_data().frame)
    with pytest.raises(ValueError, match="mode"):
        BogleBalancerEnv(loader, "holdout")
    with pytest.raises(ValueError, match="sampler"):
        BogleBalancerEnv(loader, "train", sampler="grid")


# 5. decode_action


@pytest.mark.parametrize(
    ("action", "expected"),
    [
        ([-1, -1], [0.0, 0.0]),
        ([0, 0], [0.5, 0.0]),
        ([1, 1], [1.0, 1.0]),
        ([0.5, 1e-9], [0.75, 1.0]),
        ([-0.5, -1e-9], [0.25, 0.0]),
    ],
)
def test_decode_action_values(action, expected):
    decoded = decode_action(np.array(action, dtype=np.float64))
    assert decoded.dtype == np.float64
    assert decoded.shape == (2,)
    np.testing.assert_allclose(decoded, expected)


def test_decode_action_hold_flips_at_zero():
    assert decode_action([0.0, 0.0])[1] == 0.0
    assert decode_action([0.0, np.nextafter(0, 1)])[1] == 1.0
    assert decode_action([0.0, -np.nextafter(0, 1)])[1] == 0.0


def test_decode_action_float32_edges_stay_in_range():
    for edge in (-1.0, 1.0, np.nextafter(np.float32(1), np.float32(2)), np.nextafter(np.float32(-1), np.float32(-2))):
        target = decode_action(np.array([edge, 0], dtype=np.float32))[0]
        assert 0.0 <= target <= 1.0
    assert decode_action([1 + 5e-7, 0])[0] == 1.0  # within the tolerance, clipped
    assert decode_action([-1 - 5e-7, 0])[0] == 0.0


@pytest.mark.parametrize(
    "bad",
    [[0.0], [0.0, 0.0, 0.0], [[0.0, 0.0]], [np.nan, 0.0], [0.0, np.inf], [1.01, 0.0], [0.0, -1.01], ["a", "b"]],
)
def test_decode_action_rejects_bad_input(bad):
    with pytest.raises(ValueError, match="action"):
        decode_action(bad)


# 6. Observations and rewards stay valid


def test_observations_and_rewards_are_valid_in_random_train_episodes(loader):
    floor = yaml.safe_load(SCORING_CONFIG_PATH.read_text(encoding="utf-8"))["wipeout_floor"]
    env = BogleBalancerEnv(loader, "train", episode_months=12)
    rng = np.random.default_rng(0)
    for seed in range(50):
        observation, _ = env.reset(seed=seed)
        done = False
        while not done:
            assert np.isfinite(observation).all()
            assert env.observation_space.contains(observation), dict(zip(STATE_FEATURES, observation, strict=True))
            observation, reward, _, done, _ = env.step(env.action_space.sample() if seed % 2 else rng.uniform(-1, 1, 2).astype(np.float32))
            assert np.isfinite(reward)
            assert reward >= floor
        assert env.observation_space.contains(observation)


# 7. Action wiring


def paired(loader, mode="val"):
    data = loader.validation_data(WARMUP_MONTHS) if mode == "val" else loader.test_data(WARMUP_MONTHS)
    return make(loader, mode), PortfolioEnv.from_evaluation(data)


def test_wrapper_matches_the_inner_env_with_the_decoded_action(loader):
    env, inner = paired(loader)
    env.reset()
    inner.reset()
    for action in random_actions(split_months("val"), seed=3):
        observation, reward, terminated, truncated, info = env.step(action)
        direct = inner.step(decode_action(action))
        np.testing.assert_array_equal(observation, direct.observation)
        assert reward == direct.reward
        assert info["value"] == direct.value
        assert info["rebalanced"] == direct.rebalanced
        assert info["taxes"] == direct.taxes
        assert info["fees"] == direct.fees
        assert terminated is False
        assert truncated == direct.done


def test_hold_never_rebalances(loader):
    env = make(loader, "val")
    env.reset()
    for target in np.linspace(-1, 1, split_months("val")):
        _, _, _, _, info = env.step(np.array([target, 1.0], dtype=np.float32))
        assert info["rebalanced"] is False
        assert info["hold"] is True


@pytest.mark.parametrize(("target", "check"), [(-1.0, lambda w: w < 0.1), (1.0, lambda w: w > 0.9)])
def test_extreme_targets_move_the_portfolio(loader, target, check):
    env = make(loader, "val")
    env.reset()
    for _ in range(3):
        observation, *_ = env.step(np.array([target, -1.0], dtype=np.float32))
    assert check(observation[STATE_FEATURES.index("equity_weight")])
    _, _, _, _, info = env.step(np.array([target, 1.0], dtype=np.float32))
    assert info["target_equity_weight"] == (0.0 if target < 0 else 1.0)


# 8. info


def test_info_holds_plain_python_types_and_is_not_in_the_observation(loader):
    env = make(loader, "train")
    observation, reset_info = env.reset(seed=1)
    _, _, _, _, step_info = env.step(np.array([0.0, 1.0], dtype=np.float32))
    expected_reset = {"date", "value", "baseline_value", "post_cashflow_drift"}
    expected_step = expected_reset | {"contribution", "rebalanced", "taxes", "fees", "target_equity_weight", "hold"}
    assert set(reset_info) == expected_reset
    assert set(step_info) == expected_step
    for info in (reset_info, step_info):
        for key, value in info.items():
            assert type(value) in (str, float, bool), (key, type(value))
    assert observation.shape == (len(STATE_FEATURES),)
    assert step_info["rebalanced"] is False


# 9. Misuse


def test_step_before_reset_raises(loader):
    for mode in ("train", "val"):
        with pytest.raises(RuntimeError, match="reset"):
            make(loader, mode).step(np.zeros(2, dtype=np.float32))


def test_step_after_truncation_raises(loader):
    env = make(loader, "train", episode_months=3)
    env.reset(seed=0)
    for _ in range(3):
        *_, truncated, _ = env.step(np.zeros(2, dtype=np.float32))
    assert truncated
    with pytest.raises(RuntimeError, match="done"):
        env.step(np.zeros(2, dtype=np.float32))
    env.reset()
    env.step(np.zeros(2, dtype=np.float32))  # reset recovers


def test_invalid_action_raises_and_leaves_the_env_unchanged(loader):
    env = make(loader, "val")
    env.reset()
    with pytest.raises(ValueError, match="action"):
        env.step(np.array([np.nan, 0.0], dtype=np.float32))
    _, _, _, _, info = env.step(np.zeros(2, dtype=np.float32))
    assert info["date"] == str(env.episode_dates[0].date())


# post_cashflow_drift


def test_post_cashflow_drift_matches_the_drift_seen_by_trade(loader, monkeypatch):
    """The drift reported before a step equals the gap ``_trade`` sees after investing the cash flow."""
    data = loader.validation_data(WARMUP_MONTHS)
    inner = PortfolioEnv.from_evaluation(data)
    baseline_weights = inner._baseline_weights
    seen = []
    original = PortfolioEnv._trade

    def spy(self, state, target, hold):
        # Same first half as _trade: invest the cash flow toward the target, then measure the gap.
        probe = state.copy()
        probe.cash += self._contribution + probe.unpaid
        probe.unpaid = 0.0
        self._buy_deficits(probe, np.array([target, 1 - target]), self._dates[probe.month], {"taxes": 0.0, "fees": 0.0})
        total = probe.cash + float(probe.shares @ probe.prices)
        seen.append(float(np.max(np.abs(probe.shares * probe.prices / total - np.array([target, 1 - target])))))
        return original(self, state, target, hold)

    monkeypatch.setattr(PortfolioEnv, "_trade", spy)
    inner.reset()
    reported = []
    for _ in range(split_months("val")):
        reported.append(inner.post_cashflow_drift())
        inner.step(np.array([baseline_weights[0], 1.0]))  # the target is the baseline weight
    np.testing.assert_allclose(reported, seen, rtol=0, atol=1e-12)
    assert inner.post_cashflow_drift() == 0.0  # data has ended
    assert max(reported) > 0


def test_post_cashflow_drift_does_not_change_the_state(loader):
    inner = PortfolioEnv.from_evaluation(loader.validation_data(WARMUP_MONTHS))
    inner.reset()
    before = inner._state.copy()
    inner.post_cashflow_drift()
    np.testing.assert_array_equal(inner._state.shares, before.shares)
    assert (inner._state.cash, inner._state.unpaid, inner._state.lots) == (before.cash, before.unpaid, before.lots)


def test_read_only_properties(loader):
    inner = PortfolioEnv.from_evaluation(loader.validation_data(WARMUP_MONTHS))
    assert inner.episode_length == split_months("val")
    assert len(inner.dates) == inner.episode_length + WARMUP_MONTHS + 1
    inner.baseline_values[:] = -1  # a copy, so the inner values are unharmed
    assert (inner.baseline_values >= 0).all()
    inner.reset()
    start = inner.month
    inner.step(np.array([0.75, 1.0]))
    assert inner.month == start + 1


# Factory and config


def test_make_env_builds_independent_envs_from_one_loader(loader):
    factory = make_env(loader, "train", episode_months=6)
    first, second = factory(), factory()
    assert first is not second
    assert isinstance(first, gymnasium.Env)
    first.reset(seed=1)
    assert second.source_dates is None


def test_gym_env_uses_the_shipped_settings_by_default(loader):
    assert make(loader, "val")._settings_path == SETTINGS_PATH
    assert make(loader, "val")._drag_settings_path == DRAG_SETTINGS_PATH


@pytest.mark.slow
def test_ppo_smoke(loader):
    """Wiring only: PPO can collect experience and update on CPU. Run with ``-m slow``."""
    from stable_baselines3 import PPO
    from stable_baselines3.common.env_util import make_vec_env

    vec = make_vec_env(make_env(loader, "train", episode_months=12), n_envs=1)
    PPO("MlpPolicy", vec, n_steps=64, batch_size=32, device="cpu").learn(128)
