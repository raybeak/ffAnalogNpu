"""Unit S0.3 verification tests & Stage S0 3-seed benchmark gate."""

from __future__ import annotations

import json
import pathlib

from ffAnalogNpu.core.benchmarkS0 import runStageS0Benchmark


def test_stage_s0_benchmark_gate_and_artifact(tmp_path: pathlib.Path) -> None:
    outFile = tmp_path / "s0Benchmark.json"
    report = runStageS0Benchmark(
        seeds=(42, 101, 202),
        depths=(2, 4),
        nTrain=240,
        nTest=120,
        epochs=6,
    )
    outFile.write_text(json.dumps(report, indent=2), encoding="utf-8")
    assert outFile.exists()

    # Check 2-layer results
    l2 = report["depths"]["2"]
    bpAcc = l2["BP"]["meanAcc"]
    s1CropAcc = l2["S1_cropOn"]["meanAcc"]
    s2Acc = l2["S2_dopamine"]["meanAcc"]

    assert bpAcc >= 0.75
    assert s1CropAcc >= 0.90 * bpAcc
    assert s2Acc >= 0.90 * bpAcc

    # Relative Effective Rank preservation: S1_cropOn & S2 beat BP and cropOff (no collapse)
    bpRank = l2["BP"]["minHiddenRank"]
    assert l2["S1_cropOn"]["minHiddenRank"] >= bpRank
    assert l2["S1_cropOn"]["minHiddenRank"] >= l2["S1_cropOff"]["minHiddenRank"]
    assert l2["S2_dopamine"]["minHiddenRank"] >= bpRank

    # Verify S3 and ModeA entries exist and are finite
    assert l2["S3_perturb"]["meanAcc"] > 0.35
    assert l2["ModeA_copied"]["meanAcc"] >= 0.70
