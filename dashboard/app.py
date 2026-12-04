"""Streamlit fraud monitoring dashboard with live artifact refresh."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = PROJECT_ROOT / "data" / "logs"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

st.set_page_config(page_title="Fraud Operations", layout="wide", page_icon="F")


def read_json(path: Path, default: dict) -> dict:
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return default


@st.cache_data(ttl=2)
def load_predictions() -> pd.DataFrame:
    scenario_path = LOG_DIR / "scenario_predictions.parquet"
    path = scenario_path if scenario_path.is_file() else LOG_DIR / "predictions.parquet"
    return pd.read_parquet(path) if path.is_file() else pd.DataFrame()


@st.cache_data(ttl=2)
def load_scenarios() -> pd.DataFrame:
    path = LOG_DIR / "drift_scenarios.csv"
    return pd.read_csv(path) if path.is_file() else pd.DataFrame()


@st.cache_data(ttl=2)
def load_alerts() -> pd.DataFrame:
    path = LOG_DIR / "alerts.sqlite"
    if not path.is_file():
        return pd.DataFrame()
    with sqlite3.connect(path) as connection:
        tables = {
            row[0]
            for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        if "alerts" not in tables:
            return pd.DataFrame()
        return pd.read_sql_query("SELECT * FROM alerts ORDER BY id DESC", connection)


@st.cache_data(ttl=2)
def load_retraining() -> pd.DataFrame:
    path = LOG_DIR / "alerts.sqlite"
    if not path.is_file():
        return pd.DataFrame()
    with sqlite3.connect(path) as connection:
        tables = {
            row[0]
            for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        if "retraining_log" not in tables:
            return pd.DataFrame()
        return pd.read_sql_query("SELECT * FROM retraining_log ORDER BY id DESC", connection)


def empty_state(message: str) -> None:
    st.info(message)


st.sidebar.title("Fraud Operations")
page = st.sidebar.radio(
    "View",
    [
        "Live Overview",
        "Fraud Feed",
        "Drift Monitor",
        "Performance",
        "Alerts and Retraining",
        "Simulation Control",
    ],
)
st.sidebar.caption("Auto-refreshes every 3 seconds")

predictions = load_predictions()
scenario_active = (LOG_DIR / "scenario_predictions.parquet").is_file()
stream_summary_path = (
    LOG_DIR / "scenario_stream_summary.json" if scenario_active else LOG_DIR / "stream_summary.json"
)
stream_summary = read_json(stream_summary_path, {})
scenario_results = load_scenarios()
alerts = load_alerts()
retraining = load_retraining()
retraining_summary = read_json(LOG_DIR / "retraining_summary.json", {})

if page == "Live Overview":
    st.header("Live Overview")
    columns = st.columns(7 if scenario_active else 6)
    columns[0].metric(
        "Throughput", f"{stream_summary.get('throughput_events_per_second', 0):,.1f}/s"
    )
    columns[1].metric(
        "Alert Rate",
        "-" if predictions.empty else f"{predictions['decision'].eq('fraud').mean():.2%}",
    )
    columns[2].metric("p95 Latency", f"{stream_summary.get('p95_ms', 0):.2f} ms")
    columns[3].metric("Predictions", f"{len(predictions):,}")
    if scenario_active:
        columns[4].metric("Model", stream_summary.get("model", "trained-model"))
    else:
        model_version = retraining_summary.get("model_version", "champion-v1")
        columns[4].metric("Model Version", model_version)
    if scenario_active:
        columns[5].metric("Scores Changed", stream_summary.get("changed_scores", 0))
        columns[6].metric("Dead Letters", stream_summary.get("dead_letters", 0))
    else:
        columns[5].metric("Dead Letters", stream_summary.get("dead_letters", 0))

    if scenario_active:
        if stream_summary.get("scoring_mode") == "synthetic_demo":
            st.warning(
                f"Showing illustrative {stream_summary.get('scenario', 'drift')} scenario "
                "scores from a synthetic demo scorer, not a trained fraud model."
            )
        else:
            st.info(
                f"Showing {stream_summary.get('scenario', 'drift')} scenario predictions "
                "from the trained model. Use Restore Replay in Simulation Control to return "
                "to the normal stream."
            )

    if predictions.empty:
        empty_state("Select Simulation Control and start a scenario to populate predictions.")
    else:
        timeline = predictions.reset_index().rename(columns={"index": "event"})
        timeline["event"] = timeline["event"].astype(int)

        left, right = st.columns([3, 1])
        with left:
            st.subheader("Streaming Score Trace")
            st.line_chart(
                timeline.set_index("event")[["score"]],
                y="score",
                height=360,
                use_container_width=True,
            )
            if scenario_active and "score_delta" in timeline:
                st.subheader("Scenario score change vs normal replay")
                st.line_chart(
                    timeline.set_index("event")[["score_delta"]],
                    y="score_delta",
                    height=180,
                    use_container_width=True,
                )
                st.caption(
                    f"{stream_summary.get('changed_scores', 0):,} event scores and "
                    f"{stream_summary.get('changed_decisions', 0):,} fraud decisions "
                    "differ from normal replay."
                )
            else:
                st.caption("Latest 40 scored transactions")

        with right:
            latencies = {
                "p50": stream_summary.get("p50_ms", 0),
                "p95": stream_summary.get("p95_ms", 0),
                "p99": stream_summary.get("p99_ms", 0),
            }
            latency_frame = pd.DataFrame(
                {"Percentile": list(latencies), "Latency (ms)": list(latencies.values())}
            )
            latency_fig = px.bar(
                latency_frame,
                x="Percentile",
                y="Latency (ms)",
                text="Latency (ms)",
                title="Latency Percentiles",
            )
            latency_fig.update_traces(texttemplate="%{text:.2f} ms", textposition="outside")
            latency_fig.update_layout(
                yaxis_range=[0, max(1.0, max(latencies.values()) * 1.25)], height=360
            )
            st.plotly_chart(latency_fig, use_container_width=True)

        st.subheader("Latest Predictions")
        if scenario_active and "score_delta" in predictions:
            affected = predictions.assign(
                absolute_score_delta=predictions["score_delta"].abs()
            ).nlargest(20, "absolute_score_delta")
            st.dataframe(
                affected[
                    [
                        "event_index",
                        "transaction_id",
                        "baseline_score",
                        "score",
                        "score_delta",
                        "decision",
                        "latency_ms",
                    ]
                ].sort_values("event_index"),
                use_container_width=True,
                height=300,
            )
        else:
            st.dataframe(
                predictions[["transaction_id", "score", "decision", "latency_ms"]].tail(20),
                use_container_width=True,
                height=260,
            )

elif page == "Fraud Feed":
    st.header("Fraud Feed")
    if predictions.empty:
        empty_state("No prediction records available.")
    else:
        flagged = predictions[predictions["decision"] == "fraud"].copy()
        if flagged.empty:
            st.success("No transactions currently exceed the fraud threshold.")
            st.subheader("Highest-scoring transactions not flagged")
            st.dataframe(
                predictions.sort_values("score", ascending=False)[
                    ["transaction_id", "score", "decision", "latency_ms"]
                ].head(20),
                use_container_width=True,
            )
        else:
            st.dataframe(
                flagged[
                    [
                        "transaction_id",
                        *(["baseline_score", "score_delta"] if scenario_active else []),
                        "score",
                        "decision",
                        "latency_ms",
                        "top_shap_reasons",
                    ]
                ],
                use_container_width=True,
            )

elif page == "Drift Monitor":
    st.header("Drift Monitor")
    if scenario_results.empty:
        empty_state("Run a drift scenario to generate PSI and detector delays.")
    else:
        chart = px.bar(
            scenario_results,
            x="scenario",
            y="detection_delay_seconds",
            color="detector",
            barmode="group",
            title="Estimated Detection Delay by Scenario and Detector",
            labels={"detection_delay_seconds": "Estimated delay (seconds)"},
        )
        st.plotly_chart(chart, use_container_width=True)

        heatmap = px.density_heatmap(
            scenario_results,
            x="detector",
            y="scenario",
            z="detection_delay_events",
            title="Detection Delay Heatmap",
        )
        st.plotly_chart(heatmap, use_container_width=True)

elif page == "Performance":
    st.header("Performance")
    if scenario_active:
        metrics = stream_summary.get("metrics", {})
        st.subheader(f"Scenario model performance: {stream_summary.get('scenario', 'drift')}")
        metric_columns = st.columns(4)
        for column, label, key, format_string in zip(
            metric_columns,
            ("Accuracy", "Precision", "Recall", "PR-AUC"),
            ("accuracy", "precision", "recall", "pr_auc"),
            (".2%", ".2%", ".2%", ".4f"),
            strict=True,
        ):
            value = metrics.get(key)
            column.metric(label, "-" if value is None else format(value, format_string))
        if stream_summary.get("fraud_labels", 0) == 0:
            st.warning(
                "No fraud labels were present in this scored window, so performance "
                "metrics are unavailable. Increase the event window to evaluate recall."
            )
        else:
            st.caption(
                f"Measured on {stream_summary.get('predictions', 0):,} scored scenario events; "
                f"{stream_summary.get('fraud_labels', 0):,} were fraud labels and "
                f"{stream_summary.get('dead_letters', 0):,} could not be scored."
            )

    st.subheader("Retraining demonstration (simulated)")
    performance = read_json(LOG_DIR / "retraining_summary.json", {})
    history = {}
    if not retraining.empty and "metrics_json" in retraining:
        try:
            history = json.loads(retraining.iloc[0]["metrics_json"])
        except (json.JSONDecodeError, TypeError):
            history = {}

    before = history.get("before_accuracy", performance.get("before_accuracy"))
    after = history.get("after_accuracy", performance.get("after_accuracy"))
    baseline = history.get("accuracy_baseline", performance.get("accuracy_baseline"))
    retrain_checkpoint = history.get("retrain_checkpoint", performance.get("retrain_checkpoint"))

    if (
        isinstance(before, list)
        and before
        and isinstance(after, list)
        and after
        and baseline is not None
        and retrain_checkpoint is not None
    ):
        before = [float(value) for value in before]
        after = [float(value) for value in after]
        baseline = float(baseline)
        retrain_checkpoint = int(retrain_checkpoint)
        windows_before = list(range(1, len(before) + 1))
        windows_after = list(range(retrain_checkpoint, retrain_checkpoint + len(after)))

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=windows_before,
                y=before,
                mode="lines+markers",
                name="Champion accuracy",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=windows_after,
                y=after,
                mode="lines+markers",
                name="LightGBM recovery (simulated)",
            )
        )
        fig.add_hline(
            y=baseline,
            line_dash="dash",
            line_color="green",
            annotation_text=f"Accuracy baseline ({baseline:.2f})",
        )
        fig.add_vline(
            x=retrain_checkpoint,
            line_dash="dot",
            line_color="orange",
            annotation_text="Accuracy below baseline: retrain",
        )
        all_values = before + after + [baseline]
        padding = max(0.02, (max(all_values) - min(all_values)) * 0.12)
        fig.update_layout(
            title="Simulated Accuracy Drop and LightGBM Recovery",
            xaxis_title="Evaluation Window",
            yaxis_title="Accuracy",
            yaxis_range=[max(0, min(all_values) - padding), min(1, max(all_values) + padding)],
            legend_title_text="",
        )
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Illustrative simulation only; this chart does not train a LightGBM model.")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "metric": "Simulated accuracy",
                        "before": before[-1],
                        "after": after[-1],
                        "retrained model": performance.get("retrained_model", "LightGBM"),
                    }
                ]
            ),
            use_container_width=True,
        )
    else:
        empty_state("Run the retraining demo to generate the simulated accuracy history.")

elif page == "Alerts and Retraining":
    st.header("Alerts and Retraining")
    left, right = st.columns(2)
    with left:
        st.subheader("Alerts")
        if alerts.empty:
            empty_state("No alerts recorded.")
        else:
            severities = ["all"] + sorted(alerts["severity"].dropna().unique().tolist())
            severity = st.selectbox("Severity", severities)
            filtered = alerts if severity == "all" else alerts[alerts["severity"] == severity]
            st.dataframe(filtered, use_container_width=True)
    with right:
        st.subheader("Retraining History")
        if retraining.empty:
            empty_state("No retraining decisions recorded.")
        else:
            st.dataframe(retraining, use_container_width=True)

elif page == "Simulation Control":
    st.header("Simulation Control")
    scenario = st.selectbox("Scenario", ["sudden", "gradual", "concept", "data_quality", "burst"])
    speed = st.selectbox("Replay rate (events/second)", [250, 500, 1000, 5000])

    start_col, stop_col, reset_col = st.columns(3)
    if start_col.button("Start Scenario", type="primary"):
        for filename in ("scenario_predictions.parquet", "scenario_stream_summary.json"):
            (LOG_DIR / filename).unlink(missing_ok=True)
        load_predictions.clear()

        commands = [
            [
                sys.executable,
                str(PROJECT_ROOT / "scripts" / "run_drift_scenarios.py"),
                "--start-event",
                "500",
                "--events",
                "1000",
                "--scenario",
                scenario,
                "--events-per-second",
                str(speed),
                "--score-live-stream",
            ],
        ]
        if scenario == "sudden":
            commands.append([sys.executable, str(PROJECT_ROOT / "scripts" / "run_retraining.py")])
        processes = []
        for command in commands:
            processes.append(subprocess.Popen(command, cwd=PROJECT_ROOT))
        st.session_state["simulation_processes"] = processes
        st.session_state["simulation_status"] = (
            f"Running {scenario}; estimating delay at {speed} events/second"
        )

    if stop_col.button("Stop"):
        processes = st.session_state.pop("simulation_processes", [])
        for process in processes:
            if process.poll() is None:
                process.terminate()
        st.session_state["simulation_status"] = "Stopped"

    if reset_col.button("Restore Replay"):
        for filename in ("scenario_predictions.parquet", "scenario_stream_summary.json"):
            (LOG_DIR / filename).unlink(missing_ok=True)
        load_predictions.clear()
        st.session_state.pop("simulation_processes", None)
        st.session_state["simulation_status"] = "Normal replay restored; drift results retained."

    st.success(st.session_state.get("simulation_status", "No simulation running"))

    if scenario_results.empty:
        empty_state("Scenario results will appear here after start.")
    else:
        st.dataframe(scenario_results, use_container_width=True)

try:
    from streamlit.runtime.scriptrunner import get_script_run_ctx

    if get_script_run_ctx() is not None:
        from streamlit_autorefresh import st_autorefresh

        st_autorefresh(interval=3000, key="fraud-dashboard-refresh")
except Exception:
    pass
