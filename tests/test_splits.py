"""Tests for chronological, non-overlapping 60/20/20 partitions."""

import pandas as pd

from fraud.data.splits import chronological_split, save_split_parquet


def _ordered_frame(rows: int = 100) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Time": list(range(rows)),
            "Amount": [float(index) for index in range(rows)],
            "Class": [1 if index % 10 == 0 else 0 for index in range(rows)],
        }
    )


def test_split_is_60_20_20_and_time_ordered() -> None:
    frame = _ordered_frame()

    splits = chronological_split(frame, "Time", 0.60, 0.20, 0.20)

    assert len(splits.train) == 60
    assert len(splits.validation) == 20
    assert len(splits.test) == 20
    assert splits.train["Time"].max() < splits.validation["Time"].min()
    assert splits.validation["Time"].max() < splits.test["Time"].min()
    assert splits.stream.equals(splits.test)


def test_split_partitions_do_not_overlap() -> None:
    frame = _ordered_frame()

    splits = chronological_split(frame, "Time", 0.60, 0.20, 0.20)

    train_ids = set(splits.train.index)
    validation_ids = set(splits.validation.index)
    test_ids = set(splits.test.index)
    assert train_ids.isdisjoint(validation_ids)
    assert train_ids.isdisjoint(test_ids)
    assert validation_ids.isdisjoint(test_ids)


def test_save_split_writes_parquet_and_stream(tmp_path) -> None:
    frame = _ordered_frame()
    splits = chronological_split(frame, "Time", 0.60, 0.20, 0.20)

    paths = save_split_parquet(splits, tmp_path, "Class")

    assert set(paths) == {"train", "validation", "test", "stream"}
    assert all(path.is_file() for path in paths.values())
    assert pd.read_parquet(paths["stream"])["Time"].tolist() == list(range(80, 100))
