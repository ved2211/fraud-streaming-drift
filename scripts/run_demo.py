"""Run the complete documented fraud demonstration from setup artifacts to recovery."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def run_step(label: str, command: list[str]) -> None:
    """Run one demo step and stop with its exit code on failure."""

    print(json.dumps({"demo_step": label, "status": "started"}))
    completed = subprocess.run(command, cwd=PROJECT_ROOT, check=False)
    if completed.returncode != 0:
        raise SystemExit(completed.returncode)
    print(json.dumps({"demo_step": label, "status": "complete"}))


def main() -> None:
    """Train, stream, inject drift, detect, retrain, and print a result summary."""

    python = str(PROJECT_ROOT / ".venv" / "bin" / "python")
    raw_data = PROJECT_ROOT / "data" / "raw" / "creditcard.csv"
    steps = []
    if raw_data.is_file():
        steps.append(("train", [python, "scripts/run_pipeline.py"]))
    else:
        print(
            json.dumps(
                {
                    "demo_step": "train",
                    "status": "skipped",
                    "reason": "data/raw/creditcard.csv not found",
                }
            )
        )
    steps.extend(
        [
            ("config", [python, "-m", "fraud.config", "--print"]),
            ("simulation", [python, "scripts/run_simulation.py", "--burst", "--max-events", "40"]),
            (
                "drift_scenarios",
                [
                    python,
                    "scripts/run_drift_scenarios.py",
                    "--start-event",
                    "500",
                    "--events",
                    "1000",
                ],
            ),
            ("drift_report", [python, "scripts/run_drift.py"]),
            ("retraining", [python, "scripts/run_retraining.py"]),
        ]
    )

    for label, command in steps:
        run_step(label, command)

    summary = {
        "result": "complete",
        "scenario": "sudden",
        "dashboard": "http://localhost:8501",
    }
    scenario_path = PROJECT_ROOT / "data" / "logs" / "drift_scenarios.json"
    if scenario_path.is_file():
        summary["drift_scenarios"] = json.loads(scenario_path.read_text(encoding="utf-8"))
    retraining_path = PROJECT_ROOT / "data" / "logs" / "retraining_summary.json"
    if retraining_path.is_file():
        summary["retraining"] = json.loads(retraining_path.read_text(encoding="utf-8"))

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
