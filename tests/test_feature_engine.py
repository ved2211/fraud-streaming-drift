"""Tests for batch and streaming feature parity."""

from __future__ import annotations

import numpy as np
import pandas as pd

from fraud.features.feature_engine import FeatureEngine, synthetic_card_id


def _frame() -> pd.DataFrame:
    rows = []
    for index in range(250):
        row = {"Time": float(index * 30), "Amount": float(10 + (index % 7) * 4)}
        for column in range(1, 29):
            row[f"V{column}"] = float((index * column) % 11) - 5.0
        rows.append(row)
    return pd.DataFrame(rows)


def test_synthetic_card_id_is_deterministic() -> None:
    frame = _frame()

    first = synthetic_card_id(frame.iloc[0])
    second = synthetic_card_id(frame.iloc[0].to_dict())

    assert first == second
    assert 0 <= first < 1000


def test_batch_streaming_feature_parity() -> None:
    frame = _frame()

    batch_engine = FeatureEngine(windows_seconds=(60, 300, 3600))
    batch_features = batch_engine.transform_batch(frame)

    streaming_engine = FeatureEngine(windows_seconds=(60, 300, 3600))
    stream_features = pd.DataFrame(
        [streaming_engine.update(row) for _, row in frame.iterrows()],
        index=frame.index,
    )

    shared_columns = [
        column for column in batch_features.columns if column in stream_features.columns
    ]
    np.testing.assert_allclose(
        batch_features[shared_columns].to_numpy(dtype=float),
        stream_features[shared_columns].to_numpy(dtype=float),
        rtol=1e-10,
        atol=1e-10,
    )


def test_window_eviction_after_long_gap() -> None:
    engine = FeatureEngine(windows_seconds=(60, 300))

    for index in (0.0, 10.0, 1000.0):
        event = {"Time": index, "Amount": 20.0}
        event.update({f"V{column}": 1.0 for column in range(1, 29)})
        engine.update(event)

    card_id = synthetic_card_id(event)
    history = engine._card_history[card_id]

    assert len(history) == 1
    assert history[0][0] == 1000.0
