"""Abstract and Kaggle Credit Card dataset loaders."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
import pandas as pd


class DataLoader(ABC):
    """Interface for loading a transaction dataset."""

    @abstractmethod
    def load(self) -> pd.DataFrame:
        """Load and validate a transaction frame."""


class DataValidationError(ValueError):
    """Raised when a transaction dataset violates the required schema."""


class CreditCardLoader(DataLoader):
    """Load and validate the Kaggle Credit Card Fraud dataset."""

    def __init__(
        self,
        path: str | Path,
        target_column: str = "Class",
        time_column: str = "Time",
        amount_column: str = "Amount",
    ) -> None:
        self.path = Path(path)
        self.target_column = target_column
        self.time_column = time_column
        self.amount_column = amount_column

    def load(self) -> pd.DataFrame:
        """Read CSV, validate schema and values, and return time-sorted rows."""

        if not self.path.is_file():
            raise FileNotFoundError(
                f"Dataset not found: {self.path}. Run scripts/download_data.py first."
            )

        frame = pd.read_csv(self.path)
        required = {self.time_column, self.amount_column, self.target_column}
        required.update({f"V{index}" for index in range(1, 29)})
        missing = sorted(required.difference(frame.columns))
        if missing:
            raise DataValidationError(f"Missing required columns: {missing}")

        null_columns = frame.columns[frame.isna().any()].tolist()
        if null_columns:
            raise DataValidationError(f"Null values found in columns: {null_columns}")

        numeric_columns = [column for column in frame.columns if column != self.target_column]
        nonnumeric = [
            column for column in numeric_columns if not pd.api.types.is_numeric_dtype(frame[column])
        ]
        if nonnumeric:
            raise DataValidationError(f"Non-numeric feature columns: {nonnumeric}")

        numeric = frame[numeric_columns].to_numpy(dtype=float)
        if not np.isfinite(numeric).all():
            raise DataValidationError("Non-finite values found in feature columns")

        if (frame[self.time_column] < 0).any():
            raise DataValidationError("Time column contains negative values")
        if (frame[self.amount_column] < 0).any():
            raise DataValidationError("Amount column contains negative values")

        labels = set(frame[self.target_column].drop_duplicates().tolist())
        if not labels.issubset({0, 1}):
            raise DataValidationError(f"Class must contain only 0 and 1; found {labels}")

        duplicate_count = int(frame.duplicated().sum())
        if duplicate_count:
            raise DataValidationError(f"Found {duplicate_count} duplicate rows")

        sorted_frame = frame.sort_values(self.time_column, kind="stable").reset_index(drop=True)
        if sorted_frame[self.time_column].is_monotonic_increasing is False:
            raise DataValidationError("Rows cannot be ordered by Time")
        return sorted_frame
