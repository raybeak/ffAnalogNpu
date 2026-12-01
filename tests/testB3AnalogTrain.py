"""Unit B3 verification tests for true Analog-in-the-Loop training."""

from __future__ import annotations

from ffAnalogNpu.sim.analogTrain import runAnalogInLoopTrain


def test_analog_in_loop_training_10pct_and_15pct_vth_mismatch() -> None:
    report = runAnalogInLoopTrain(
        seeds=(42,),
        numLayers=4,
        sigmaVthList=(0.10, 0.15),
        adcBits=10,
        nTrain=200,
        nTest=100,
        epochs=6,
    )
    m10 = report["bySigmaVth"]["0.10"]
    m15 = report["bySigmaVth"]["0.15"]

    assert m10["S1_cropOn"]["meanAcc"] >= 0.90
    assert m10["S2_dopamine"]["meanAcc"] >= 0.85

    assert m15["S1_cropOn"]["meanAcc"] >= 0.90
    assert m15["S1_cropOn"]["meanAcc"] >= m15["BP_mismatched"]["meanAcc"] - 0.02
