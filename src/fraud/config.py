"""Typed YAML configuration loading and environment overlays."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Literal

import yaml
from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field, model_validator

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"


class ProjectConfig(BaseModel):
    """Project-wide reproducibility settings."""

    name: str
    random_seed: int = Field(default=42, ge=0)


class PathConfig(BaseModel):
    """Filesystem paths used by the project."""

    model_config = ConfigDict(protected_namespaces=())

    raw_data: str
    processed_data: str
    log_data: str
    model_artifact: str
    comparison_report: str
    report_output: str


class DataConfig(BaseModel):
    """Dataset and chronological split settings."""

    source: Literal["kaggle", "local"] = "kaggle"
    kaggle_dataset: str
    target_column: str
    time_column: str
    card_id_column: str | None = None
    amount_column: str
    train_fraction: float = Field(gt=0.0, lt=1.0)
    validation_fraction: float = Field(gt=0.0, lt=1.0)
    test_fraction: float = Field(gt=0.0, lt=1.0)
    stream_fraction: float = Field(gt=0.0, lt=1.0)

    @model_validator(mode="after")
    def validate_split_fractions(self) -> DataConfig:
        """Require all dataset partitions to be numerically exhausted."""

        total = self.train_fraction + self.validation_fraction + self.test_fraction
        if abs(total - 1.0) > 1e-9:
            raise ValueError("train_fraction + validation_fraction + test_fraction must equal 1.0")
        if self.stream_fraction >= 1.0:
            raise ValueError("stream_fraction must be less than 1.0")
        return self


class FeatureConfig(BaseModel):
    """Feature-engineering configuration."""

    pca_columns: list[str]
    rolling_windows_seconds: list[int]
    key_drift_features: list[str]


class ModelConfig(BaseModel):
    """Model selection and evaluation settings."""

    primary: Literal["lightgbm", "xgboost", "logistic"]
    comparisons: list[Literal["lightgbm", "xgboost", "logistic"]]
    fixed_precision: float = Field(gt=0.0, le=1.0)
    minimum_recall: float = Field(default=0.85, gt=0.0, le=1.0)
    f2_beta: float = Field(default=2.0, gt=0.0)
    cost_false_negative: float = Field(gt=0.0)
    cost_false_positive: float = Field(gt=0.0)
    review_cost: float = Field(default=10.0, ge=0.0)
    tuning_enabled: bool = False
    tuning_trials: int = Field(default=5, ge=1)
    scaler: Literal["standard", "robust"]
    calibration: Literal["isotonic", "sigmoid", "none"]


class StreamConfig(BaseModel):
    """Local replay stream settings."""

    backend: Literal["local", "kafka"] = "local"
    replay_rate_per_second: int = Field(gt=0)
    queue_size: int = Field(gt=0)
    label_delay_events: int = Field(gt=0)
    p95_latency_target_ms: float = Field(gt=0.0)


class TrackingConfig(BaseModel):
    """Experiment tracking configuration."""

    backend: Literal["mlflow", "none"] = "mlflow"
    mlflow_tracking_uri: str
    experiment_name: str


class DriftConfig(BaseModel):
    """Drift detector thresholds and windows."""

    reference_window: int = Field(gt=0)
    current_window: int = Field(gt=0)
    psi_bins: int = Field(gt=1)
    psi_stable_threshold: float = Field(gt=0.0)
    psi_warning_threshold: float = Field(gt=0.0)
    psi_threshold: float = Field(gt=0.0)
    ks_alpha: float = Field(gt=0.0, lt=1.0)
    prediction_drift_threshold: float = Field(gt=0.0)
    performance_window: int = Field(gt=0)
    performance_recall_drop_threshold: float = Field(gt=0.0)
    performance_pr_auc_drop_threshold: float = Field(gt=0.0)
    adwin_delta: float = Field(gt=0.0, lt=1.0)
    page_hinkley_delta: float = Field(gt=0.0)
    page_hinkley_threshold: float = Field(gt=0.0)


class AlertConfig(BaseModel):
    """Alert storage and notification settings."""

    sqlite_path: str
    severity_threshold: Literal["info", "warning", "critical"]
    sink: list[Literal["sqlite", "log"]]


class RetrainingConfig(BaseModel):
    """Gated retraining policy."""

    enabled: bool
    cooldown_events: int = Field(gt=0)
    minimum_new_labels: int = Field(gt=0)
    psi_gate: float = Field(gt=0.0)
    recall_drop_gate: float = Field(gt=0.0)
    validation_recall_floor: float = Field(gt=0.0, le=1.0)


class SASConfig(BaseModel):
    """SAS integration selection and operations."""

    model_config = ConfigDict(protected_namespaces=())

    mode: Literal["off", "saspy", "swat", "proc_python"] = "off"
    key_features: list[str]
    upload_training_data: bool
    train_benchmark: bool
    compute_psi: bool
    register_model: bool
    model_manager_name: str


class FraudConfig(BaseModel):
    """Top-level project configuration."""

    project: ProjectConfig
    paths: PathConfig
    data: DataConfig
    features: FeatureConfig
    model: ModelConfig
    stream: StreamConfig
    tracking: TrackingConfig
    drift: DriftConfig
    alerts: AlertConfig
    retraining: RetrainingConfig
    sas: SASConfig


def _deep_overlay(base: dict, overlay: dict) -> dict:
    """Recursively overlay environment data onto a YAML dictionary."""

    merged = dict(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_overlay(merged[key], value)
        elif value is not None:
            merged[key] = value
    return merged


def load_config(config_path: str | Path | None = None) -> FraudConfig:
    """Load YAML, .env values, and supported environment overrides."""

    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open("r", encoding="utf-8") as config_file:
        raw_config = yaml.safe_load(config_file)

    environment = dotenv_values(PROJECT_ROOT / ".env")
    sas_mode = os.getenv("SAS_MODE") or environment.get("SAS_MODE")
    mlflow_uri = os.getenv("MLFLOW_TRACKING_URI") or environment.get("MLFLOW_TRACKING_URI")

    overlay: dict = {}
    if sas_mode:
        overlay.setdefault("sas", {})["mode"] = sas_mode
    if mlflow_uri:
        overlay.setdefault("tracking", {})["mlflow_tracking_uri"] = mlflow_uri

    return FraudConfig.model_validate(_deep_overlay(raw_config, overlay))


def main() -> None:
    """Print the validated configuration as JSON for setup verification."""

    parser = argparse.ArgumentParser(description="Load the fraud project configuration")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--print", dest="print_config", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.print_config:
        print(json.dumps(config.model_dump(), indent=2))


if __name__ == "__main__":
    main()
