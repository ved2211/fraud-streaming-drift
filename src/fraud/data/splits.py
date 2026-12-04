"""Chronological train, validation, test, and replay partitioning."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from fraud.utils.logging import configure_logging, get_logger


@dataclass(frozen=True)
class SplitFrames:
    """Four named views of a chronological fraud dataset."""

    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    stream: pd.DataFrame


def chronological_split(
    frame: pd.DataFrame,
    time_column: str,
    train_fraction: float,
    validation_fraction: float,
    test_fraction: float,
) -> SplitFrames:
    """Split a time-sorted frame into disjoint chronological partitions."""

    fractions = train_fraction + validation_fraction + test_fraction
    if abs(fractions - 1.0) > 1e-9:
        raise ValueError("train, validation, and test fractions must sum to 1.0")
    if not frame[time_column].is_monotonic_increasing:
        raise ValueError("Input must be sorted by time before chronological splitting")

    row_count = len(frame)
    train_end = int(row_count * train_fraction)
    validation_end = train_end + int(row_count * validation_fraction)

    train = frame.iloc[:train_end].copy()
    validation = frame.iloc[train_end:validation_end].copy()
    test = frame.iloc[validation_end:].copy()

    if train.empty or validation.empty or test.empty:
        raise ValueError("Chronological split produced an empty partition")

    return SplitFrames(
        train=train,
        validation=validation,
        test=test,
        stream=test.copy(),
    )


def save_split_parquet(
    splits: SplitFrames,
    output_directory: str | Path,
    target_column: str,
) -> dict[str, Path]:
    """Persist partitions and log fraud ratios for every split."""

    configure_logging()
    logger = get_logger(__name__)
    destination = Path(output_directory)
    destination.mkdir(parents=True, exist_ok=True)

    paths: dict[str, Path] = {}
    for name, frame in (
        ("train", splits.train),
        ("validation", splits.validation),
        ("test", splits.test),
        ("stream", splits.stream),
    ):
        path = destination / f"{name}.parquet"
        frame.to_parquet(path, index=False)
        paths[name] = path

        fraud_count = int(frame[target_column].sum())
        ratio = fraud_count / len(frame) if len(frame) else 0.0
        logger.info(
            "Partition saved",
            partition=name,
            rows=len(frame),
            fraud_count=fraud_count,
            fraud_ratio=round(ratio, 8),
            path=str(path),
        )

    return paths
