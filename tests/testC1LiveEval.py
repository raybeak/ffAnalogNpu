"""Unit C1 verification tests for live-ready Meta-Calibrator stress harness."""

from __future__ import annotations

import json
import pathlib

from ffAnalogNpu.calib.liveEval import _makeBackend, runLiveCalibEval
from llmCalibratorSim.calibrators import OpenAiCompatibleBackend, PiCliBackend


def test_live_calib_eval_oracle_and_flaky_mock(tmp_path: pathlib.Path) -> None:
    report = runLiveCalibEval(backendKind="oracle", seed=42, nCycles=14, timeoutSec=5.0)
    pid = report["pidBaseline"]
    oracle = report["evaluated"]
    flaky = report["flakyAdversarial"]

    assert oracle["parseSuccessRate"] == 1.0
    assert oracle["endTestAcc"] >= pid["endTestAcc"] - 0.02
    assert not oracle["watchdogTripped"]

    assert 0.0 < flaky["parseSuccessRate"] < 1.0
    assert flaky["endTestAcc"] >= pid["endTestAcc"] - 0.02
    assert flaky["peakTestAcc"] >= 0.85
    assert flaky["rollbackCount"] >= 1

    serialized = json.dumps(report)
    assert "LLM_API_KEY" not in serialized
    assert "Bearer" not in serialized
    outFile = tmp_path / "c2.json"
    outFile.write_text(serialized, encoding="utf-8")
    assert outFile.exists()


def test_make_backend_passes_model_name_string() -> None:
    piBackend = _makeBackend(
        "pi", seed=42, timeoutSec=5.0, modelName="demo/model", thinking="off"
    )
    assert isinstance(piBackend, PiCliBackend)
    assert piBackend.model == "demo/model"
    assert piBackend.thinking == "off"

    httpBackend = _makeBackend(
        "openai", seed=42, timeoutSec=5.0, modelName="demo-llm", baseUrl="http://localhost:8000/v1"
    )
    assert isinstance(httpBackend, OpenAiCompatibleBackend)
    assert httpBackend.model == "demo-llm"
    assert httpBackend.baseUrl == "http://localhost:8000/v1"
