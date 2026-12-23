from __future__ import annotations

import pytest

from foundation_model.core.config import ModelConfig, apply_overrides, load_model_config, stable_hash
from foundation_model.core.errors import ConfigError
from foundation_model.core.estimates import count_parameters, kv_cache_bytes, weights_bytes
from foundation_model.core.flags import FLAG_NAMES, SafetyFlags, parse_flag

# Analytic parameter counts of the shipped profiles (recomputed by count_parameters).
EXPECTED_PARAMS = {
    "debug": 779_648,
    "debug_moe": 1_112_960,
    "research": 100_684_032,
    "scalable": 8_030_269_440,
}


@pytest.mark.parametrize("name,expected", sorted(EXPECTED_PARAMS.items()))
def test_profile_parameter_counts(name: str, expected: int) -> None:
    assert count_parameters(load_model_config(name)).total == expected


@pytest.mark.parametrize("name", ["debug", "debug_moe", "research", "research_moe", "scalable", "scalable_moe"])
def test_all_profiles_validate(name: str) -> None:
    cfg = load_model_config(name)
    cfg.validate()
    assert cfg.hidden_size % cfg.num_heads == 0
    assert cfg.num_heads % cfg.num_kv_heads == 0


def test_unknown_keys_are_rejected() -> None:
    with pytest.raises(ConfigError):
        load_model_config("debug", ["not_a_field=1"])


def test_overrides_and_hash_change() -> None:
    a = load_model_config("debug")
    b = load_model_config("debug", ["num_layers=2"])
    assert b.num_layers == 2
    assert a.sha256() != b.sha256()
    assert stable_hash(a) == a.sha256()


def test_invalid_head_layout_rejected() -> None:
    with pytest.raises(ConfigError):
        load_model_config("debug", ["attention.num_kv_heads=3"]).validate()


def test_apply_overrides_parses_values() -> None:
    data = apply_overrides({"a": {"b": 1}}, ["a.b=2", "c=true", "d=[1, 2]"])
    assert data == {"a": {"b": 2}, "c": True, "d": [1, 2]}


def test_memory_estimates_are_positive_and_scale() -> None:
    cfg = load_model_config("debug")
    assert weights_bytes(cfg, "bfloat16") * 2 == weights_bytes(cfg, "float32")
    assert kv_cache_bytes(cfg, 2, 100, "float32") == 2 * kv_cache_bytes(cfg, 1, 100, "float32")


def test_flags_default_false_and_only_exact_true_enables(monkeypatch: pytest.MonkeyPatch) -> None:
    flags = SafetyFlags.from_env()
    assert all(not flags.is_enabled(name) for name in FLAG_NAMES)
    for raw in ("true", "True", "TRUE", " true "):
        assert parse_flag(raw) is True  # documented: case-insensitive literal "true"
    for raw in ("1", "yes", "on", "enabled", "truee", "", None):
        assert parse_flag(raw) is False


def test_model_config_roundtrip(tmp_path) -> None:  # type: ignore[no-untyped-def]
    cfg = load_model_config("debug_moe")
    path = tmp_path / "cfg.yaml"
    cfg.save_yaml(path)
    again = ModelConfig.from_yaml(path)
    assert again.sha256() == cfg.sha256()
