# Limitations and Residual Risk

- Real model metrics require the Kaggle dataset and a successful `make train` run.
- Synthetic card buckets are not true card identities.
- Label delay is event-count based and not a real settlement-delay model.
- Kafka is an interface only; Docker and a broker are not required or implemented.
- In-process load tests exclude network, serialization, and broker latency.
- Evidently fallback HTML may not contain every Evidently diagnostic.
- SAS output is mocked in unit tests and requires an actual SAS session for live validation.
- The retraining simulation demonstrates the flow but real retraining must consume delayed labels and recent labeled stream rows.
