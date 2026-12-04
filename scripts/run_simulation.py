"""Run an end-to-end local replay and streaming scoring simulation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from fraud.config import load_config  # noqa: E402
from fraud.features.feature_engine import FeatureEngine  # noqa: E402
from fraud.streaming.backend import LocalQueueBackend  # noqa: E402
from fraud.streaming.consumer import StreamingConsumer, latency_percentiles  # noqa: E402
from fraud.streaming.producer import LabelReleaser, ReplayProducer  # noqa: E402


def main() -> None:
    """Replay held-out transactions and print predictions and latency percentiles."""

    parser = argparse.ArgumentParser(description="Run local fraud replay")
    parser.add_argument("--burst", action="store_true")
    parser.add_argument("--max-events", type=int, default=500)
    args = parser.parse_args()

    config = load_config()
    processed = PROJECT_ROOT / config.paths.processed_data
    stream_path = processed / "stream.parquet"
    if not stream_path.is_file():
        raise FileNotFoundError("Run scripts/run_pipeline.py before make simulate")

    frame = pd.read_parquet(stream_path).head(args.max_events)
    backend = LocalQueueBackend(queue_size=config.stream.queue_size)

    model_path = PROJECT_ROOT / config.paths.model_artifact
    if model_path.is_file():
        artifact = joblib.load(model_path)
        pipeline = artifact["pipeline"]
        threshold = float(artifact["threshold"])
        feature_engine = artifact["feature_engine"]
        feature_columns = artifact["feature_columns"]
    else:
        import numpy as np

        class DemoPredictor:
            def predict_proba(self, features: pd.DataFrame):
                return np.asarray([[0.7, 0.3] for _ in range(len(features))])

        pipeline = DemoPredictor()
        threshold = 0.5
        feature_engine = FeatureEngine()
        feature_columns = None

    producer = ReplayProducer(
        backend,
        events_per_second=config.stream.replay_rate_per_second,
        burst_mode=args.burst,
    )
    releaser = LabelReleaser(
        backend,
        label_delay_events=config.stream.label_delay_events,
    )
    consumer = StreamingConsumer(
        backend,
        feature_engine,
        pipeline,
        threshold,
        feature_columns=feature_columns,
    )

    producer.replay(frame)
    for index, row in frame.iterrows():
        releaser.submit(str(index), row)

    predictions = 0
    while predictions + len(consumer.dead_letters) < len(frame):
        record = consumer.process_one(timeout=0.01)
        if record is None:
            continue
        predictions += 1
        if predictions <= 5:
            print(json.dumps(record, sort_keys=True))

    releaser.flush()
    percentiles = latency_percentiles(list(consumer.latencies_ms))
    elapsed_seconds = max(len(frame) / config.stream.replay_rate_per_second, 0.001)
    summary = {
        "predictions": predictions,
        "dead_letters": len(consumer.dead_letters),
        "throughput_events_per_second": round(predictions / elapsed_seconds, 2),
        **percentiles,
    }

    log_directory = PROJECT_ROOT / config.paths.log_data
    log_directory.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(consumer.predictions).to_parquet(
        log_directory / "predictions.parquet",
        index=False,
    )
    (log_directory / "stream_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
