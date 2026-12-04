"""Tests for the end-to-end demo script and Make target."""

from pathlib import Path


def test_demo_script_exists() -> None:
    assert Path("scripts/run_demo.py").is_file()


def test_makefile_exposes_demo() -> None:
    makefile = Path("Makefile").read_text(encoding="utf-8")

    assert "demo:" in makefile
    assert "run_demo.py" in makefile
