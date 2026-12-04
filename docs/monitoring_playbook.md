# Monitoring Playbook

## Stable

`PSI < 0.10`

No action beyond normal monitoring. Continue collecting labels and recording detection delay.

## Data Drift Warning

`0.10 <= PSI < 0.25`

1. Check the feature distribution and upstream source changes.
2. Confirm missing/null or mapping failures.
3. Compare against KS-test and Wasserstein significance.
4. Do not retrain solely on one warning signal.

## Data Drift Critical

`PSI >= 0.25`

1. Alert operations and data owners.
2. Inspect the affected feature and concurrent prediction drift.
3. Confirm at least the configured number of critical features or performance evidence.
4. Evaluate retraining only after minimum-label and cooldown gates pass.

## Prediction Drift

Score PSI/KS or the alert-rate control chart crosses its threshold.

- Verify calibration, threshold, and upstream feature-generation parity.
- Compare score distribution with reference quantiles.
- Inspect latency/dead-letter failures before assuming model degradation.

## Performance Drift

Rolling PR-AUC falls by more than the configured 15% relative threshold, or precision/recall/cost crosses tolerance.

1. Confirm delayed-label joins have sufficient labeled events.
2. Inspect false negatives, false positives, and missed-fraud cost.
3. Trigger retraining if minimum new-label and cooldown conditions pass.
4. Gate promotion with recent holdout improvement and original-test non-regression.

## Data Quality Alert

Missing column or null feature:

1. Stop or isolate affected upstream replay/source.
2. Restore schema and replay dead-letter events.
3. Do not accept automated retraining from null-contaminated labels/features.

## Retrain Rejected

Keep the champion. Record the exact reason: margin missing, test regression, insufficient labels, or cooldown. Increase monitoring frequency and inspect challenger data quality.
