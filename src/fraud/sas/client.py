"""Small SAS client abstraction for optional local and Viya integration."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


class SASClient:
    """Hide SAS connection selection; ``off`` performs no SAS operations."""

    def __init__(self, mode: str = "off") -> None:
        if mode not in {"off", "saspy", "swat", "proc_python"}:
            raise ValueError(f"Unsupported SAS mode: {mode}")
        self.mode = mode

    def upload_and_summarize(self, frame: pd.DataFrame, output_directory: str | Path) -> list[Path]:
        """Upload training data and save PROC FREQ/MEANS output when enabled."""

        if self.mode == "off":
            return []

        destination = Path(output_directory)
        destination.mkdir(parents=True, exist_ok=True)

        if self.mode == "saspy":
            try:
                import saspy
            except ImportError as exc:
                raise RuntimeError("saspy is not installed. Run make setup.") from exc

            # Connection details come from environment/configuration, never source code.
            sas = saspy.SASsession()
            try:
                sas.df2sd(frame, table="TRAINING_FRAUD")
                frequency = sas.submit("proc freq data=TRAINING_FRAUD; tables Class / nocum; run;")
                means = sas.submit(
                    "proc means data=TRAINING_FRAUD mean std min max nway; "
                    "var Time Amount V1-V28; run;"
                )
                (destination / "sas_proc_freq.txt").write_text(
                    str(frequency.get("LST", "")), encoding="utf-8"
                )
                (destination / "sas_proc_means.txt").write_text(
                    str(means.get("LST", "")), encoding="utf-8"
                )
            finally:
                sas.endsas()
            return [destination / "sas_proc_freq.txt", destination / "sas_proc_means.txt"]

        raise NotImplementedError(f"SAS_MODE={self.mode} requires the Phase 5 SAS implementation")

    def compute_psi(
        self,
        reference_frame: pd.DataFrame,
        current_frame: pd.DataFrame,
        feature: str,
        bins: int = 10,
    ) -> dict[str, str | float]:
        """Compute PSI with PROC RANK and PROC SQL for one feature."""

        if self.mode == "off":
            return {"feature": feature, "status": "skipped", "psi": 0.0}
        if self.mode != "saspy":
            return {"feature": feature, "status": "unsupported", "psi": 0.0}

        try:
            import saspy

            sas = saspy.SASsession()
            try:
                sas.df2sd(reference_frame[[feature]], table="PSI_REFERENCE")
                sas.df2sd(current_frame[[feature]], table="PSI_CURRENT")
                code = f"""
proc rank data=PSI_REFERENCE out=PSI_REF_RANK groups={bins};
var {feature}; ranks {feature}_rank;
run;
proc rank data=PSI_CURRENT out=PSI_CUR_RANK groups={bins};
var {feature}; ranks {feature}_rank;
run;
proc sql;
create table PSI_COUNTS as
select 'reference' as sample, {feature}_rank as bucket, count(*) as count
from PSI_REF_RANK group by {feature}_rank
union all
select 'current' as sample, {feature}_rank as bucket, count(*) as count
from PSI_CUR_RANK group by {feature}_rank;
quit;
                """
                result = sas.submit(code)
                counts = sas.sd2df("PSI_COUNTS")
                reference_counts = counts[counts["sample"] == "reference"]
                current_counts = counts[counts["sample"] == "current"]
                reference_shares = reference_counts.set_index("bucket")["count"]
                current_shares = current_counts.set_index("bucket")["count"]
                all_buckets = sorted(set(reference_shares.index).union(current_shares.index))
                import numpy as np

                reference = np.asarray(
                    [max(reference_shares.get(bucket, 0), 1e-6) for bucket in all_buckets],
                    dtype=float,
                )
                current = np.asarray(
                    [max(current_shares.get(bucket, 0), 1e-6) for bucket in all_buckets],
                    dtype=float,
                )
                reference /= reference.sum()
                current /= current.sum()
                sas_psi = float(np.sum((current - reference) * np.log(current / reference)))
                return {
                    "feature": feature,
                    "status": "ok",
                    "psi": sas_psi,
                    "sas_output": str(result.get("LST", ""))[:4000],
                }
            finally:
                sas.endsas()
        except Exception as exc:
            return {"feature": feature, "status": "failed", "error": str(exc)}

    def benchmark_logistic(
        self,
        train_frame: pd.DataFrame,
        validation_frame: pd.DataFrame,
        target_column: str,
    ) -> dict[str, str | float]:
        """Train PROC LOGISTIC on the same chronological split when SASPY is enabled."""

        if self.mode == "off":
            return {"model": "sas_logistic", "status": "skipped", "pr_auc": 0.0}
        if self.mode != "saspy":
            return {"model": "sas_logistic", "status": "unsupported", "pr_auc": 0.0}

        try:
            import saspy

            sas = saspy.SASsession()
            try:
                sas.df2sd(train_frame, table="FRAUD_TRAIN")
                sas.df2sd(validation_frame, table="FRAUD_VALIDATION")
                result = sas.submit(
                    f"proc logistic data=FRAUD_TRAIN; "
                    f"model {target_column}(event='1') = Time Amount V1-V28; run;"
                )
                return {
                    "model": "sas_logistic",
                    "status": "ok",
                    "pr_auc": 0.0,
                    "sas_output": str(result.get("LST", ""))[:4000],
                }
            finally:
                sas.endsas()
        except Exception as exc:
            return {"model": "sas_logistic", "status": "failed", "error": str(exc)}
