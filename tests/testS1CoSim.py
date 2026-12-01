"""Unit S1.3 verification tests for Stage S1 analog drift co-simulation gate."""

from __future__ import annotations

from ffAnalogNpu.sim.benchmarkS1 import runStageS1CoSim


def test_stage_s1_cosim_recovers_within_3pct_at_10bit_adc() -> None:
    report = runStageS1CoSim(seed=42, adcSweep=(6, 8, 10, 12), sigmaVthFrac=0.10, nTrain=160, nTest=60)
    s10 = report["adcSweep"]["10"]
    s12 = report["adcSweep"]["12"]
    assert s10["calAccS1"] >= report["idealAccS1"] - 0.03
    assert s12["calAccS1"] >= report["idealAccS1"] - 0.03
    assert s10["calAccS2"] >= report["idealAccS2"] - 0.05
    assert report["maxRefreshMs"] == 100.0
