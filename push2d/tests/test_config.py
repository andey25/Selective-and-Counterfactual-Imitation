import pytest

from scs.config import CONFIG_DIR, config_hash, load_config, load_resolved, save_config


def test_defaults_match_spec():
    cfg = load_config()
    assert cfg.condition.name == "c0"
    assert cfg.method.name == "bc"
    assert cfg.env.probe_len == 40
    assert cfg.env.substeps == 10
    assert cfg.env.control_dt == pytest.approx(0.05)
    assert cfg.env.mu_levels["mu_high"] == 0.5
    assert cfg.env.goal == (256.0, 256.0)
    assert cfg.data.chunk_len == 8
    assert cfg.env.task_mode == "release"


def test_timed_arrival_config():
    cfg = load_config(["env=timed_arrival"])
    assert cfg.env.task_mode == "timed_arrival"
    assert 0 < cfg.env.target_steps < cfg.env.max_steps
    assert cfg.env.target_window > 0


@pytest.mark.parametrize("path", sorted((CONFIG_DIR / "condition").glob("*.yaml")), ids=str)
def test_every_condition_loads(path):
    cfg = load_config([f"condition={path.stem}"])
    assert cfg.condition.name == path.stem


@pytest.mark.parametrize("path", sorted((CONFIG_DIR / "method").glob("*.yaml")), ids=str)
def test_every_method_loads(path):
    cfg = load_config([f"method={path.stem}"])
    assert cfg.method.name == path.stem


def test_group_and_field_overrides():
    cfg = load_config(["condition=c2_rho09", "method=scs", "train.steps=10000", "seed=3"])
    assert cfg.condition.rho == 0.9
    assert cfg.method.lambda_resp > 0
    assert cfg.train.steps == 10000
    assert cfg.seed == 3


def test_int_override_is_coerced_to_float():
    cfg = load_config(["env.sigma_gain=2"])
    assert isinstance(cfg.env.sigma_gain, float) and cfg.env.sigma_gain == 2.0


@pytest.mark.parametrize(
    "override",
    ["train.stepz=1", "foo=1", "train.steps=abc", "condition=nope", "condition.rho=1.5", "seed"],
)
def test_bad_overrides_raise(override):
    with pytest.raises((KeyError, TypeError, ValueError, FileNotFoundError)):
        load_config([override])


def test_save_and_reload_roundtrip(tmp_path):
    cfg = load_config(["condition=c1", "method=inv", "train.lr=1e-3"])
    save_config(cfg, tmp_path / "config.yaml")
    assert load_resolved(tmp_path / "config.yaml") == cfg


def test_config_hash_is_stable_and_sensitive():
    assert config_hash(load_config()) == config_hash(load_config())
    assert config_hash(load_config()) != config_hash(load_config(["env.sigma_vel=1.0"]))
