# Gated Retraining

Retraining triggers on three feature-level critical drift, relative PR-AUC degradation, or schedule. It also enforces minimum new labels and a minimum event cooldown.

The challenger training set combines recent labeled stream data with an older-data sample. It is evaluated on a recent chronological holdout and on the original test partition.

Promotion requires challenger improvement by the configured PR-AUC margin on recent holdout data and no original-test PR-AUC regression. Otherwise the champion remains active.

Promoted artifacts can be hot-swapped into `StreamingConsumer` through `hot_swap()` without restarting. SQLite and MLflow receive the reason and before/after metrics.
