"""Tests for Kaggle credential detection and download behavior."""

from scripts.download_data import _has_kaggle_credentials


def test_missing_credentials_are_detectable(monkeypatch, tmp_path) -> None:
    monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
    monkeypatch.delenv("KAGGLE_KEY", raising=False)
    monkeypatch.setattr("scripts.download_data.Path.home", lambda: tmp_path)

    assert _has_kaggle_credentials() is False


def test_environment_credentials_are_detectable(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("KAGGLE_USERNAME", "test-user")
    monkeypatch.setenv("KAGGLE_KEY", "test-key")
    monkeypatch.setattr("scripts.download_data.Path.home", lambda: tmp_path)

    assert _has_kaggle_credentials() is True
