import yaml

from strategies.baseline import load_settings
from utils.scoring_funcs.scoring_funcs import CONFIG_PATH, _load_weights


def test_load_settings_sees_edits_and_returns_private_copies(tmp_path):
    path = tmp_path / "settings.yaml"
    path.write_text(yaml.safe_dump({"inflows": {"value": 1}}), encoding="utf-8")
    first = load_settings(path)
    first["inflows"]["value"] = 999  # mutating a result must not leak into the cache
    assert load_settings(path)["inflows"]["value"] == 1
    path.write_text(yaml.safe_dump({"inflows": {"value": 2, "extra": True}}), encoding="utf-8")
    assert load_settings(path) == {"inflows": {"value": 2, "extra": True}}


def test_score_weights_see_edits(tmp_path):
    path = tmp_path / "config.yaml"
    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    assert _load_weights(path).excess_return == config["excess_return_weight"]
    path.write_text(yaml.safe_dump({**config, "excess_return_weight": 7}), encoding="utf-8")
    assert _load_weights(path).excess_return == 7
