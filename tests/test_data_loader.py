"""Tests for credit-card loading and validation behavior."""

from pathlib import Path

import pandas as pd
import pytest

from fraud.data.loader import CreditCardLoader, DataValidationError


def _valid_frame(rows: int = 20) -> pd.DataFrame:
    frame = {
        "Time": range(rows),
        "Amount": [10.0 + index for index in range(rows)],
        "Class": [0] * rows,
    }
    for index in range(1, 29):
        frame[f"V{index}"] = [float(index)] * rows
    frame = pd.DataFrame(frame)
    frame.loc[0, "Class"] = 1
    return frame


def test_credit_card_loader_sorts_and_validates(tmp_path: Path) -> None:
    source = tmp_path / "creditcard.csv"
    frame = _valid_frame().sort_values("Time", ascending=False)
    frame.to_csv(source, index=False)

    loaded = CreditCardLoader(source).load()

    assert loaded["Time"].is_monotonic_increasing
    assert loaded["Time"].iloc[0] == 0


def test_credit_card_loader_rejects_missing_columns(tmp_path: Path) -> None:
    source = tmp_path / "creditcard.csv"
    pd.DataFrame({"Time": [0], "Amount": [1.0], "Class": [0]}).to_csv(source, index=False)

    with pytest.raises(DataValidationError, match="Missing required columns"):
        CreditCardLoader(source).load()


def test_credit_card_loader_rejects_duplicate_rows(tmp_path: Path) -> None:
    source = tmp_path / "creditcard.csv"
    frame = _valid_frame(2)
    frame.loc[1, "Time"] = 1
    pd.concat([frame, frame], ignore_index=True).to_csv(source, index=False)

    with pytest.raises(DataValidationError, match="duplicate rows"):
        CreditCardLoader(source).load()


def test_credit_card_loader_rejects_negative_amount(tmp_path: Path) -> None:
    source = tmp_path / "creditcard.csv"
    frame = _valid_frame()
    frame.loc[0, "Amount"] = -1.0
    frame.to_csv(source, index=False)

    with pytest.raises(DataValidationError, match="negative"):
        CreditCardLoader(source).load()
