# Synthetic Card and Rolling Features

The Kaggle Credit Card dataset does not contain a card identifier. `FeatureEngine` creates `card_id` as a deterministic SHA-256 bucket from `Time` and `V1` through `V28`. The default 1,000 buckets are synthetic and must not be interpreted as real merchant or customer identities.

Base features are `log1p(Amount)`, hour-of-day derived from `Time`, all `V1` through `V28`, and `card_id`.

For each configured rolling window, the engine provides pre-event count, sum, mean, and max. `time_since_last_transaction` is measured since the prior event in the same synthetic card bucket. `amount_zscore` is computed against prior card amounts in the longest configured window using population standard deviation. The first event and zero-variance histories receive a z-score of zero.

Batch and streaming paths call the same `_base_features` and `update` logic. `transform_batch(df)` sorts chronologically and applies `update` row by row, while `update(event)` is used directly for replay.
