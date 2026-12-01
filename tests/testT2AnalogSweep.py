"""Track 2 tests: gradient stability of upgraded BpMlpBaseline and analog breaking-point sweep."""

from __future__ import annotations

import math

import numpy as np

from ffAnalogNpu.core.bpBaseline import BpMlpBaseline, makeInputProjector
from ffAnalogNpu.sim.analogSweep import runTrack2BreakingPointSweep
from llmCalibratorSim.driftEnv import SyntheticClusterDataset


def test_upgraded_bp_residual_l16_no_gradient_explosion() -> None:
    dsTr = SyntheticClusterDataset(seed=42)
    dsTe = SyntheticClusterDataset(seed=42)
    dsTe.rng = np.random.default_rng(9042)
    proj = makeInputProjector(32, 16, seed=42)
    tr = dsTr.sampleBatch(240, 0, "none")
    te = dsTe.sampleBatch(120, 0, "none")
    xTr = np.stack([proj @ s.x for s in tr], axis=0)
    yTr = np.array([s.trueCatIdx for s in tr], dtype=np.int64)
    xTe = np.stack([proj @ s.x for s in te], axis=0)
    yTe = np.array([s.trueCatIdx for s in te], dtype=np.int64)

    bp = BpMlpBaseline(width=16, numLayers=16, numClasses=4, seed=42)
    for _ in range(6):
        for x, y in zip(xTr, yTr):
            loss = bp.trainStep(x, int(y), lr=0.05, clipGrad=True)
            assert math.isfinite(loss)

    for w in bp._W:
        assert np.all(np.isfinite(w))
    acc = sum(1 for x, y in zip(xTe, yTe) if bp.predict(x).predClass == int(y)) / len(yTe)
    assert acc >= 0.85


def test_track2_breaking_point_sweep_smoke() -> None:
    report = runTrack2BreakingPointSweep(
        seeds=(42,),
        piTrimSigmas=(0.10, 0.30),
        adcList=(6, 10),
        droopList=(1.0, 0.95),
        depthList=(4, 8),
    )
    assert "piTrim_on" in report["piTrimAblation"]
    assert "piTrim_off" in report["piTrimAblation"]
    assert "adc6_droop0.950" in report["adcDroopCliff"]
    assert "L4" in report["deepAnalogScaling"]
    assert "L8" in report["deepAnalogScaling"]
    assert report["piTrimAblation"]["piTrim_on"]["0.10"]["S1_cropOn"]["meanAcc"] >= 0.85
