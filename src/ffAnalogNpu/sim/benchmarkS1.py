"""Stage S1 Analog Drift Co-Simulation & ADC Spec Extraction (Unit S1.3)."""

from __future__ import annotations

import json
import pathlib
from typing import Any

import numpy as np

from ffAnalogNpu.calib.safeCalibrator import OneHotPerCellPiTrim, SafeAdvisoryCalibrator
from ffAnalogNpu.core.layers import classGroupGoodness, l2Normalize
from ffAnalogNpu.core.models import FfModelS1, FfModelS2, makeInputProjector
from ffAnalogNpu.sim.analogMac import AnalogMacConfig, UnipolarMosfetCrossbar4x4
from llmCalibratorSim.driftEnv import SyntheticClusterDataset


def _predictAnalog(
    model: FfModelS1,
    x: np.ndarray,
    xbar: UnipolarMosfetCrossbar4x4,
    trimmer: OneHotPerCellPiTrim | None = None,
) -> int:
    xRaw = np.asarray(x, dtype=np.float64)
    hPrev = xRaw
    gTotal = np.zeros(model.numClasses, dtype=np.float64)
    for W, b, skip in zip(model.weights, model.biases, model.skips):
        xHat = l2Normalize(hPrev)
        if trimmer is not None:
            # Evaluate each 4x4 tile with calibrated PI trim
            dOut, dIn = W.shape
            pre = np.zeros(dOut, dtype=np.float64)
            for r in range(0, dOut, 4):
                rEnd = min(r + 4, dOut)
                for cIdx in range(0, dIn, 4):
                    cEnd = min(cIdx + 4, dIn)
                    wTile = np.zeros((4, 4), dtype=np.float64)
                    xTile = np.zeros(4, dtype=np.float64)
                    wTile[: rEnd - r, : cEnd - cIdx] = W[r:rEnd, cIdx:cEnd]
                    xTile[: cEnd - cIdx] = xHat[cIdx:cEnd]
                    xbar.vTrim = np.zeros((4, 4), dtype=np.float64)
                    xbar.programWeights(wTile)
                    trimmer.vTrim[:] = 0.0
                    trimmer._integral[:] = 0.0
                    for _ in range(3):
                        trimmer.calibrateStep(xbar, wTile)
                    pre[r:rEnd] += xbar.matmul4x4(xTile)[: rEnd - r]
        else:
            pre, _ = xbar.matmulTiled(xHat, W)
        hComp = np.maximum(pre + b, 0.0)
        hFull = skip.combine(xRaw, hPrev, hComp) if skip is not None else hComp
        gTotal += classGroupGoodness(hComp, model.numClasses)
        hPrev = hFull
    return int(np.argmax(gTotal))


def runStageS1CoSim(
    seed: int = 42,
    adcSweep: tuple[int, ...] = (6, 8, 10, 12),
    sigmaVthFrac: float = 0.10,
    nTrain: int = 200,
    nTest: int = 80,
) -> dict[str, Any]:
    """Co-simulate S1/S2 models over 4x4 MOSFET non-idealities + 1-Hot PI + Safe Calibrator."""
    trainEnv = SyntheticClusterDataset(seed=seed)
    testEnv = SyntheticClusterDataset(seed=seed)
    testEnv.rng = np.random.default_rng(seed + 9000)
    proj = makeInputProjector(32, 16, seed=seed)

    trBatch = trainEnv.sampleBatch(nTrain, 0, "none")
    teBatch = testEnv.sampleBatch(nTest, 0, "none")
    xTr = np.stack([proj @ s.x for s in trBatch], axis=0)
    yTr = np.array([s.trueCatIdx for s in trBatch], dtype=np.int64)
    xTe = np.stack([proj @ s.x for s in teBatch], axis=0)
    yTe = np.array([s.trueCatIdx for s in teBatch], dtype=np.int64)

    s1 = FfModelS1(16, 2, 4, 2.0, True, seed=seed)
    s2 = FfModelS2(16, 2, 4, 2.0, True, seed=seed)
    for _ in range(6):
        for x, y in zip(xTr, yTr):
            s1.trainStep(x, int(y), lr=0.06)
            s2.trainStep(x, int(y), lr=0.08)

    idealS1 = sum(1 for x, y in zip(xTe, yTe) if s1.predict(x).predClass == int(y)) / len(yTe)
    idealS2 = sum(1 for x, y in zip(xTe, yTe) if s2.predict(x).predClass == int(y)) / len(yTe)

    adcResults: dict[str, dict[str, float]] = {}
    for bits in adcSweep:
        cfg = AnalogMacConfig(sigmaVthFrac=sigmaVthFrac, adcBits=bits, rLeak=1e9, cGate=100e-9)
        xbarRaw = UnipolarMosfetCrossbar4x4(cfg, seed=seed)
        xbarCal = UnipolarMosfetCrossbar4x4(cfg, seed=seed)
        trimmer = OneHotPerCellPiTrim(calPulseV=0.050, kp=0.70, ki=0.30)

        rawAccS1 = sum(1 for x, y in zip(xTe, yTe) if _predictAnalog(s1, x, xbarRaw) == int(y)) / len(yTe)
        calAccS1 = sum(
            1 for x, y in zip(xTe, yTe) if _predictAnalog(s1, x, xbarCal, trimmer) == int(y)
        ) / len(yTe)
        calAccS2 = sum(
            1 for x, y in zip(xTe, yTe) if _predictAnalog(s2, x, xbarCal, trimmer) == int(y)
        ) / len(yTe)
        adcResults[str(bits)] = {
            "rawAccS1": round(float(rawAccS1), 4),
            "calAccS1": round(float(calAccS1), 4),
            "calAccS2": round(float(calAccS2), 4),
            "gapVsIdealS1": round(float(idealS1 - calAccS1), 4),
        }

    # Verify SafeAdvisoryCalibrator runs cleanly on simulated telemetry
    cal = SafeAdvisoryCalibrator(minWindow=32)
    telemetry = [
        {
            "decision_id": i,
            "ext_enum": teBatch[i].extEnum,
            "pred_cat": f"cat_{s1.predict(xTe[i]).predClass}",
            "actual_cat": f"cat_{int(yTe[i])}",
            "outcome": "TP" if s1.predict(xTe[i]).predClass == int(yTe[i]) else "FP",
            "raw_goodness_G": float(np.max(s1.predict(xTe[i]).classGoodness)),
            "confidence_p": float(s1.predict(xTe[i]).confidence),
            "timestamp_s": 1764150000 + i,
        }
        for i in range(40)
    ]
    _, dec = cal.proposeAndGuard(telemetry, {"alpha": s1.alpha}, lambda p, _: p, lambda _: idealS1)

    return {
        "seed": seed,
        "sigmaVthFrac": sigmaVthFrac,
        "idealAccS1": round(float(idealS1), 4),
        "idealAccS2": round(float(idealS2), 4),
        "adcSweep": adcResults,
        "calibratorCheck": dec.reason,
        "maxRefreshMs": 100.0,
    }


if __name__ == "__main__":
    report = runStageS1CoSim()
    outPath = pathlib.Path("artifacts/s1SpecGate.json")
    outPath.parent.mkdir(parents=True, exist_ok=True)
    outPath.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
