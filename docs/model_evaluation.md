# Model Evaluation and Artifact

Models are evaluated by chronological train/validation/test partitions. SMOTE is applied only inside candidate training data; validation and test labels are never resampled.

Validation rows are split chronologically: the first half calibrates probabilities and the second half selects the highest threshold that meets the configured `model.minimum_recall` target. Candidate models are ranked by PR-AUC. The test partition is used once for final metrics.

The reported cost is missed fraud amount plus a configurable false-alarm review cost. Lowering the threshold to meet a higher recall target can substantially increase false alarms, so inspect precision, recall, and the confusion matrix together. Accuracy is not reported as the primary result.

The saved artifact contains the feature engine, calibrated pipeline, threshold, feature names, test metrics, test scores, and reference feature/score statistics.
