# Local Streaming Simulation

The replay uses `LocalQueueBackend`, a thread-safe in-process queue. `ReplayProducer` publishes transaction rows with stable `transaction_id` values and source timestamps. `LabelReleaser` keeps true labels for a configurable number of events before publishing them by transaction ID.

`StreamingConsumer` performs event validation, `FeatureEngine.update`, calibrated model scoring, threshold decision, prediction logging, retry with exponential backoff, and dead-letter collection.

Run:

```bash
PYTHONPATH=src .venv/bin/python scripts/run_simulation.py --burst --max-events 500
```

The script prints the first five predictions and a JSON summary containing throughput plus p50, p95, and p99 latency.
