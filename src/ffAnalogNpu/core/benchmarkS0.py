"""Stage S0 3-seed benchmark & crop-skip ablation runner (Unit S0.3)."""

from __future__ import annotations

import json
import pathlib
import time
from typing import Any

import numpy as np

from ffAnalogNpu.core.layers import effectiveRank
from ffAnalogNpu.core.models import (
    BpMlpBaseline,
    FfModelS1,
    FfModelS2,
    FfModelS3,
    makeInputProjector,
)
from llmCalibratorSim.driftEnv import SyntheticClusterDataset
from llmCalibratorSim.ffModel import ForwardForwardClassifier


def _evalModel(
    model: Any,
    xTr: np.ndarray,
    yTr: np.ndarray,
    xTe: np.ndarray,
    yTe: np.ndarray,
    lr: float,
    epochs: int,
) -> tuple[float, float, float]:
    t0 = time.perf_counter()
    for _ in range(epochs):
        for x, y in zip(xTr, yTr):
            model.trainStep(x, int(y), lr=lr)
    elapsedMs = (time.perf_counter() - t0) * 1000.0
    acc = sum(1 for x, y in zip(xTe, yTe) if model.predict(x).predClass == int(y)) / len(yTe)
    hiddens = model.getHiddenActivations(xTe)
    minRank = min(effectiveRank(h) for h in hiddens) if hiddens else 0.0
    return float(acc), float(minRank), float(elapsedMs)


def runStageS0Benchmark(
    seeds: tuple[int, ...] = (42, 101, 202),
    depths: tuple[int, ...] = (2, 4),
    nTrain: int = 240,
    nTest: int = 120,
    epochs: int = 6,
) -> dict[str, Any]:
    """Run 3-seed benchmark comparing BP, ModeA, S1 (crop off/on), S2, and S3."""
    results: dict[str, dict[str, dict[str, float]]] = {}
    for depth in depths:
        perModel: dict[str, list[tuple[float, float, float]]] = {}
        for seed in seeds:
            trainEnv = SyntheticClusterDataset(seed=seed)
            testEnv = SyntheticClusterDataset(seed=seed)
            testEnv.rng = np.random.default_rng(seed + 9000)
            trainBatch = trainEnv.sampleBatch(nTrain, 0, "none")
            testBatch = testEnv.sampleBatch(nTest, 0, "none")

            proj = makeInputProjector(32, 16, seed=seed)
            xTr = np.stack([proj @ s.x for s in trainBatch], axis=0)
            yTr = np.array([s.trueCatIdx for s in trainBatch], dtype=np.int64)
            xTe = np.stack([proj @ s.x for s in testBatch], axis=0)
            yTe = np.array([s.trueCatIdx for s in testBatch], dtype=np.int64)

            specs: list[tuple[str, Any, float, int]] = [
                ("BP", BpMlpBaseline(16, depth, 4, seed), 0.05, epochs),
                ("S1_cropOff", FfModelS1(16, depth, 4, 2.0, False, seed), 0.06, epochs),
                ("S1_cropOn", FfModelS1(16, depth, 4, 2.0, True, seed), 0.06, epochs),
                ("S2_dopamine", FfModelS2(16, depth, 4, 2.0, True, seed), 0.08, epochs),
                ("S3_perturb", FfModelS3(16, depth, 4, 0.08, True, seed), 0.06, epochs * 2),
            ]
            for name, model, lr, ep in specs:
                perModel.setdefault(name, []).append(_evalModel(model, xTr, yTr, xTe, yTe, lr, ep))

            if depth == 2:
                t0 = time.perf_counter()
                modeA = ForwardForwardClassifier(seed=seed)
                for _ in range(epochs):
                    for s in trainBatch:
                        modeA.trainStep(s.x, s.trueCatIdx, s.extEnum, lr=0.08)
                ms = (time.perf_counter() - t0) * 1000.0
                accA = sum(
                    1 for s in testBatch if modeA.predict(s.x, s.extEnum)[0] == s.trueCatIdx
                ) / len(testBatch)
                perModel.setdefault("ModeA_copied", []).append((float(accA), 0.0, float(ms)))

        depthSummary: dict[str, dict[str, float]] = {}
        for name, rows in perModel.items():
            accs = np.array([r[0] for r in rows], dtype=np.float64)
            ranks = np.array([r[1] for r in rows], dtype=np.float64)
            times = np.array([r[2] for r in rows], dtype=np.float64)
            depthSummary[name] = {
                "meanAcc": round(float(np.mean(accs)), 4),
                "stdAcc": round(float(np.std(accs)), 4),
                "minHiddenRank": round(float(np.mean(ranks)), 3),
                "meanMs": round(float(np.mean(times)), 2),
            }
        results[str(depth)] = depthSummary
    return {"seeds": list(seeds), "depths": results}


if __name__ == "__main__":
    report = runStageS0Benchmark()
    outPath = pathlib.Path("artifacts/s0Benchmark.json")
    outPath.parent.mkdir(parents=True, exist_ok=True)
    outPath.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
