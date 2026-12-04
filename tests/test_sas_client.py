"""Tests for the SAS integration abstraction."""

import sys
import types
from pathlib import Path

import pandas as pd

from fraud.sas.client import SASClient


def test_sas_off_mode_skips_every_sas_step(tmp_path: Path) -> None:
    frame = pd.DataFrame({"Time": [0], "Amount": [1.0], "Class": [0]})

    files = SASClient(mode="off").upload_and_summarize(frame, tmp_path)

    assert files == []
    assert list(tmp_path.iterdir()) == []


def test_sas_off_benchmark_is_reported_as_skipped(tmp_path: Path) -> None:
    train = pd.DataFrame({"Time": [0], "Amount": [1.0], "Class": [0]})

    row = SASClient(mode="off").benchmark_logistic(train, train, "Class")

    assert row["model"] == "sas_logistic"
    assert row["status"] == "skipped"


def test_sas_psi_cross_check_is_skipped_in_off_mode(tmp_path: Path) -> None:
    frame = pd.DataFrame({"Amount": [1.0, 2.0, 3.0], "V17": [-1.0, 0.0, 1.0]})

    python_psi = __import__("fraud.monitoring.drift", fromlist=["psi"]).psi(
        frame["Amount"].to_numpy(),
        frame["Amount"].to_numpy(),
    )
    sas_result = SASClient(mode="off").compute_psi(frame, frame, "Amount")

    assert python_psi == 0.0
    assert sas_result["status"] == "skipped"


def test_saspy_benchmark_and_psi_are_mocked(monkeypatch, tmp_path: Path) -> None:
    class MockSAS:
        def SASsession(self):
            return self

        def df2sd(self, frame, table):
            return table

        def submit(self, code):
            return {"LST": "mock sas output"}

        def sd2df(self, table):
            return pd.DataFrame(
                {
                    "sample": ["reference", "reference", "current", "current"],
                    "bucket": [0, 1, 0, 1],
                    "count": [50, 50, 40, 60],
                }
            )

        def endsas(self):
            return None

    mock_module = types.ModuleType("saspy")
    mock_module.SASsession = lambda: MockSAS()
    monkeypatch.setitem(sys.modules, "saspy", mock_module)

    frame = pd.DataFrame({"Time": [0, 1], "Amount": [1.0, 2.0], "Class": [0, 1], "V1": [0.0, 1.0]})
    client = SASClient(mode="saspy")

    benchmark = client.benchmark_logistic(frame, frame, "Class")
    psi = client.compute_psi(frame, frame, "Amount")

    assert benchmark["status"] == "ok"
    assert psi["status"] == "ok"
    assert psi["psi"] >= 0.0


def test_saspy_upload_is_mocked(monkeypatch, tmp_path: Path) -> None:
    class MockSAS:
        def SASsession(self):
            return self

        def df2sd(self, frame, table):
            return table

        def submit(self, code):
            return {"LST": "mock sas output"}

        def endsas(self):
            return None

    mock_module = types.ModuleType("saspy")
    mock_module.SASsession = lambda: MockSAS()
    monkeypatch.setitem(sys.modules, "saspy", mock_module)

    frame = pd.DataFrame({"Time": [0], "Amount": [1.0], "Class": [0], "V1": [0.0]})
    outputs = SASClient(mode="saspy").upload_and_summarize(frame, tmp_path)

    assert len(outputs) == 2
    assert all(path.is_file() for path in outputs)
