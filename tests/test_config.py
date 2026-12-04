"""Tests for typed configuration loading and SAS environment overlays."""

from fraud.config import DEFAULT_CONFIG_PATH, load_config


def test_load_default_config() -> None:
    config = load_config(DEFAULT_CONFIG_PATH)

    assert config.project.random_seed == 42
    assert config.data.target_column == "Class"
    split_total = (
        config.data.train_fraction + config.data.validation_fraction + config.data.test_fraction
    )
    assert abs(split_total - 1.0) < 1e-9


def test_sas_mode_environment_overlay(monkeypatch) -> None:
    monkeypatch.setenv("SAS_MODE", "saspy")

    config = load_config(DEFAULT_CONFIG_PATH)

    assert config.sas.mode == "saspy"


def test_invalid_fraction_schema(tmp_path) -> None:
    config_text = DEFAULT_CONFIG_PATH.read_text(encoding="utf-8")
    config_text = config_text.replace("train_fraction: 0.60", "train_fraction: 0.40")
    bad_config = tmp_path / "bad.yaml"
    bad_config.write_text(config_text, encoding="utf-8")

    try:
        load_config(bad_config)
    except Exception as exc:
        assert "train_fraction" in str(exc) or "must equal 1.0" in str(exc)
    else:
        raise AssertionError("Invalid split fractions were accepted")
