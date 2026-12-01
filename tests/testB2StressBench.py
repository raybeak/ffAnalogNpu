"""Unit B2 verification tests for nonlinear spiral & continuous regression stress bench."""

from __future__ import annotations

from ffAnalogNpu.core.stressBench import runStageB2StressBench


def test_b2_nonlinear_spiral_and_regression_gates() -> None:
    report = runStageB2StressBench(seeds=(42, 101, 202), spiralEpochs=24, regEpochs=32)
    sp = report["spiral_L4"]
    rg = report["regression_L2"]

    assert sp["BP_Adam"]["meanAcc"] >= 0.60
    assert sp["S1_cropOn"]["meanAcc"] >= 0.55
    assert sp["S3_scheduled"]["meanAcc"] >= 0.35

    assert rg["BP_Adam"]["mseReductionPct"] >= 60.0
    assert rg["S3_scheduled"]["mseReductionPct"] >= 40.0
