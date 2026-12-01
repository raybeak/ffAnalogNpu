"""Unit S1.2 verification tests for 1-Hot PI Trim and Safe Advisory LLM Calibrator."""

from __future__ import annotations

from typing import Any

import numpy as np

from ffAnalogNpu.calib.safeCalibrator import OneHotPerCellPiTrim, SafeAdvisoryCalibrator
from ffAnalogNpu.sim.analogMac import AnalogMacConfig, UnipolarMosfetCrossbar4x4
from llmCalibratorSim.calibrators import CalibrationCommand, CalibratorBackend


class _ToxicBackend(CalibratorBackend):
    def propose(self, sanitizedRecords: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "global_delta": {"d_theta": -0.15, "d_alpha": 0.20, "d_beta": 0.0, "d_T": 0.0},
            "group_overrides": {},
            "recommended_action": "adjust_params",
            "diagnosis": "toxic_shift",
        }


class _BrokenJsonBackend(CalibratorBackend):
    def propose(self, sanitizedRecords: list[dict[str, Any]]) -> str:
        return "not valid json { NaN"


def _make_valid_records(n: int = 36) -> list[dict[str, Any]]:
    return [
        {
            "decision_id": i,
            "ext_enum": "doc_slide",
            "pred_cat": "cat_0",
            "actual_cat": "cat_0" if i % 2 == 0 else "cat_1",
            "outcome": "TP" if i % 2 == 0 else "FP",
            "raw_goodness_G": 1.2,
            "confidence_p": 0.8,
            "timestamp_s": 1764150000 + i,
        }
        for i in range(n)
    ]


def test_one_hot_4pulse_pi_trim_reduces_vth_mismatch_below_5pct() -> None:
    cfg = AnalogMacConfig(sigmaVthFrac=0.10, adcBits=12, thermalNoiseStd=1e-4)
    xbar = UnipolarMosfetCrossbar4x4(cfg, seed=42)
    rng = np.random.default_rng(42)
    w = rng.uniform(-0.7, 0.7, size=(4, 4))
    xs = [rng.uniform(-1.0, 1.0, size=(4,)) for _ in range(16)]

    xbar.programWeights(w)
    beforeErr = np.mean(
        [np.linalg.norm(xbar.matmul4x4(x) - w @ x) / (np.linalg.norm(w @ x) + 1e-8) for x in xs]
    )

    trimmer = OneHotPerCellPiTrim(calPulseV=0.050, kp=0.70, ki=0.30)
    for _ in range(8):
        trimmer.calibrateStep(xbar, w)

    afterErr = np.mean(
        [np.linalg.norm(xbar.matmul4x4(x) - w @ x) / (np.linalg.norm(w @ x) + 1e-8) for x in xs]
    )
    assert afterErr < beforeErr
    assert afterErr < 0.05


def test_safe_calibrator_rolls_back_toxic_proposal_and_blocks_pii() -> None:
    cal = SafeAdvisoryCalibrator(backend=_ToxicBackend(), minWindow=32, maxRegress=0.01)
    records = _make_valid_records(36)
    params = {"alpha": 2.0, "theta": 1.5}

    def applyFn(p: dict[str, float], cmd: CalibrationCommand) -> dict[str, float]:
        p["alpha"] += cmd.globalDelta["d_alpha"]
        return p

    # Toxic proposal drops score from 0.90 to 0.70 -> must rollback
    outParams, dec = cal.proposeAndGuard(
        records, params, applyFn, evalFn=lambda p: 0.90 if p["alpha"] == 2.0 else 0.70
    )
    assert not dec.accepted
    assert dec.rolledBack
    assert outParams["alpha"] == 2.0
    assert cal.rollbackCount == 1

    # PII / disallowed key must be blocked by sanitizer
    badRecs = _make_valid_records(36)
    badRecs[0]["filename"] = "/etc/passwd"
    out2, dec2 = cal.proposeAndGuard(badRecs, params, applyFn, evalFn=lambda p: 0.90)
    assert not dec2.accepted
    assert "sanitizer_blocked" in dec2.reason
    assert dec2.watchdogTripped
    assert out2 == params


def test_safe_calibrator_trips_watchdog_on_repeated_parse_faults() -> None:
    cal = SafeAdvisoryCalibrator(backend=_BrokenJsonBackend(), minWindow=32, maxConsecutiveFaults=2)
    records = _make_valid_records(36)
    params = {"alpha": 2.0}
    _, d1 = cal.proposeAndGuard(records, params, lambda p, _: p, lambda _: 0.8)
    _, d2 = cal.proposeAndGuard(records, params, lambda p, _: p, lambda _: 0.8)
    assert not d1.watchdogTripped
    assert d2.watchdogTripped
