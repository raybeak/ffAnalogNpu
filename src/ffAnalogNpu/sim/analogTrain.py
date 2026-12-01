"""True Analog-in-the-Loop On-the-Go Training over 4x4 MOSFET Crossbar (Unit B3)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np

from ffAnalogNpu.calib.safeCalibrator import OneHotPerCellPiTrim
from ffAnalogNpu.core.bpBaseline import _clipNorm, _rmsNorm
from ffAnalogNpu.core.layers import classGroupGoodness, depthLogScale, l2Normalize
from ffAnalogNpu.core.models import BpMlpBaseline, FfModelS1, FfModelS2, makeInputProjector
from ffAnalogNpu.sim.analogMac import AnalogMacConfig, UnipolarMosfetCrossbar4x4
from llmCalibratorSim.driftEnv import SyntheticClusterDataset


def _forwardAnalogFf(
    model: FfModelS1,
    xBatch: np.ndarray,
    xbar: UnipolarMosfetCrossbar4x4,
    droopDecay: float,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    xRaw = np.atleast_2d(np.asarray(xBatch, dtype=np.float64))
    hPrev = xRaw
    xHats: list[np.ndarray] = []
    hComps: list[np.ndarray] = []
    hFulls: list[np.ndarray] = []
    for W, b, skip in zip(model.weights, model.biases, model.skips):
        xHat = l2Normalize(hPrev)
        pre, _ = xbar.matmulMatrixFast(xHat, W, droopDecay=droopDecay)
        hComp = np.maximum(pre + b, 0.0)
        hFull = skip.combine(xRaw, hPrev, hComp) if skip is not None else hComp
        xHats.append(xHat)
        hComps.append(hComp)
        hFulls.append(hFull)
        hPrev = hFull
    return xHats, hComps, hFulls


def _evalAnalogFf(
    model: FfModelS1,
    xTe: np.ndarray,
    yTe: np.ndarray,
    xbar: UnipolarMosfetCrossbar4x4,
    droopDecay: float,
) -> float:
    _, hComps, _ = _forwardAnalogFf(model, xTe, xbar, droopDecay)
    gTotal = np.sum([classGroupGoodness(hc, model.numClasses) for hc in hComps], axis=0)
    preds = np.argmax(gTotal, axis=-1)
    return float(np.mean(preds == yTe))


def _trainAnalogFfBatch(
    model: FfModelS1,
    xBatch: np.ndarray,
    yBatch: np.ndarray,
    xbar: UnipolarMosfetCrossbar4x4,
    droopDecay: float,
    lr: float,
    isS2: bool,
) -> None:
    xHats, hComps, _ = _forwardAnalogFf(model, xBatch, xbar, droopDecay)
    bsz = xBatch.shape[0]
    allClasses = np.arange(model.numClasses)

    if isS2 and isinstance(model, FfModelS2):
        gTotal = np.sum([classGroupGoodness(hc, model.numClasses) for hc in hComps], axis=0)
        preds = np.argmax(gTotal, axis=-1)
        rBatch = float(np.mean(preds == yBatch))
        model.emaReward = 0.9 * model.emaReward + 0.1 * rBatch
        m = float(np.clip(1.0 - model.emaReward, 0.05, 1.0))
        model.lastDopamine = m
        scales = [depthLogScale(l, model.numLayers) * m for l in range(1, model.numLayers + 1)]
    else:
        scales = [1.0] * model.numLayers

    for l, (xHat, hComp) in enumerate(zip(xHats, hComps)):
        gAll = classGroupGoodness(hComp, model.numClasses)  # (B, C)
        group = hComp.shape[-1] // model.numClasses
        scale = scales[l]
        for idx in range(bsz):
            tc = int(yBatch[idx])
            gPos = float(gAll[idx, tc])
            others = allClasses[allClasses != tc]
            negIdx = int(others[int(np.argmax(gAll[idx, others]))])
            gNeg = float(gAll[idx, negIdx])
            sig = 1.0 / (1.0 + math.exp(-float(np.clip(model.alpha * (gNeg - gPos), -30.0, 30.0))))
            step = lr * sig * scale / bsz
            xh = xHat[idx]
            for cls, sign in ((tc, 1.0), (negIdx, -1.0)):
                r0, r1 = cls * group, (cls + 1) * group
                model.weights[l][r0:r1] += sign * step * xh[None, :]
                model.biases[l][r0:r1] += sign * step


def _forwardAnalogBpCached(
    bp: BpMlpBaseline,
    xBatch: np.ndarray,
    xbar: UnipolarMosfetCrossbar4x4,
    droopDecay: float,
) -> tuple[list[np.ndarray], np.ndarray, list[tuple[np.ndarray, np.ndarray, np.ndarray, bool]]]:
    h = np.atleast_2d(np.asarray(xBatch, dtype=np.float64))
    hs: list[np.ndarray] = []
    caches: list[tuple[np.ndarray, np.ndarray, np.ndarray, bool]] = []
    for W, b in zip(bp._W, bp._b):
        hNorm, rms = _rmsNorm(h)
        pre, _ = xbar.matmulMatrixFast(hNorm, W, droopDecay=droopDecay)
        act = np.maximum(pre + b, 0.0)
        hasSkip = h.shape[-1] == W.shape[0]
        hOut = (h + bp.resScale * act) if hasSkip else act
        caches.append((hNorm, rms, act, hasSkip))
        hs.append(hOut)
        h = hOut
    logits = h @ bp._Wout.T + bp._bout
    logits -= np.max(logits, axis=1, keepdims=True)
    expL = np.exp(logits)
    probs = expL / np.sum(expL, axis=1, keepdims=True)
    return hs, probs, caches


def _forwardAnalogBp(
    bp: BpMlpBaseline,
    xBatch: np.ndarray,
    xbar: UnipolarMosfetCrossbar4x4,
    droopDecay: float,
) -> tuple[list[np.ndarray], np.ndarray]:
    hs, probs, _ = _forwardAnalogBpCached(bp, xBatch, xbar, droopDecay)
    return hs, probs


def _trainAnalogBpBatch(
    bp: BpMlpBaseline,
    xBatch: np.ndarray,
    yBatch: np.ndarray,
    xbar: UnipolarMosfetCrossbar4x4,
    droopDecay: float,
    lr: float,
) -> None:
    """Forward uses mismatched analog crossbar; backward uses nominal W ONLY (never xbar.vTh)."""
    hs, probs, caches = _forwardAnalogBpCached(bp, xBatch, xbar, droopDecay)
    bsz = xBatch.shape[0]
    dLogits = probs.copy()
    dLogits[np.arange(bsz), yBatch] -= 1.0
    dLogits /= float(bsz)
    dh = dLogits @ bp._Wout
    dWout = _clipNorm(dLogits.T @ hs[-1], bp.maxGradNorm)
    dbout = _clipNorm(np.sum(dLogits, axis=0), bp.maxGradNorm)
    bp._Wout -= lr * dWout
    bp._bout -= lr * dbout
    for i in range(bp.numLayers - 1, -1, -1):
        hNorm, rms, act, hasSkip = caches[i]
        dAct = (dh * bp.resScale) if hasSkip else dh
        dPre = dAct * (act > 0.0)
        dW = _clipNorm(dPre.T @ hNorm, bp.maxGradNorm)
        db = _clipNorm(np.sum(dPre, axis=0), bp.maxGradNorm)
        dHNorm = dPre @ bp._W[i]
        projMean = np.mean(dHNorm * hNorm, axis=-1, keepdims=True)
        dHIn = (dHNorm - hNorm * projMean) / rms
        dh = (dh + dHIn) if hasSkip else dHIn
        bp._W[i] -= lr * dW
        bp._b[i] -= lr * db


def runAnalogInLoopTrain(
    seeds: tuple[int, ...] = (42,),
    numLayers: int = 4,
    sigmaVthList: tuple[float, ...] = (0.10, 0.15),
    adcBits: int = 10,
    nTrain: int = 200,
    nTest: int = 100,
    epochs: int = 6,
    batchSize: int = 10,
    usePiTrim: bool = True,
    droopDecay: float | None = None,
) -> dict[str, Any]:
    """Train BP_mismatched, S1_cropOn, and S2_dopamine directly through noisy analog forward passes."""
    t0 = time.perf_counter()
    byMismatch: dict[str, dict[str, dict[str, float]]] = {}
    for sigmaVth in sigmaVthList:
        accLists: dict[str, list[float]] = {"BP_mismatched": [], "S1_cropOn": [], "S2_dopamine": []}
        piRmsList: list[float] = []
        for seed in seeds:
            trainEnv = SyntheticClusterDataset(seed=seed)
            testEnv = SyntheticClusterDataset(seed=seed)
            testEnv.rng = np.random.default_rng(seed + 9000)
            tr = trainEnv.sampleBatch(nTrain, 0, "none")
            te = testEnv.sampleBatch(nTest, 0, "none")
            proj = makeInputProjector(32, 16, seed=seed)
            xTr = np.stack([proj @ s.x for s in tr], axis=0)
            yTr = np.array([s.trueCatIdx for s in tr], dtype=np.int64)
            xTe = np.stack([proj @ s.x for s in te], axis=0)
            yTe = np.array([s.trueCatIdx for s in te], dtype=np.int64)

            cfg = AnalogMacConfig(sigmaVthFrac=sigmaVth, adcBits=adcBits, rLeak=2e7, cGate=100e-9)
            effDroop = (
                float(np.exp(-0.05 / max(cfg.rLeak * cfg.cGate, 1e-12)))
                if droopDecay is None
                else float(droopDecay)
            )

            xbarBp = UnipolarMosfetCrossbar4x4(cfg, seed=seed)
            xbarS1 = UnipolarMosfetCrossbar4x4(cfg, seed=seed)
            xbarS2 = UnipolarMosfetCrossbar4x4(cfg, seed=seed)

            bp = BpMlpBaseline(16, numLayers, 4, seed=seed)
            s1 = FfModelS1(16, numLayers, 4, 2.0, True, seed=seed)
            s2 = FfModelS2(16, numLayers, 4, 2.0, True, seed=seed)

            trimmer = OneHotPerCellPiTrim(calPulseV=0.050, kp=0.65, ki=0.25) if usePiTrim else None
            refTile = s1.weights[0][:4, :4].copy()

            for _ in range(epochs):
                if trimmer is not None:
                    xbarS1.programWeights(refTile)
                    rms = trimmer.calibrateStep(xbarS1, refTile)
                    piRmsList.append(rms)
                    xbarS2.vTrim = trimmer.vTrim.copy()
                    xbarBp.vTrim = trimmer.vTrim.copy()
                for i in range(0, nTrain, batchSize):
                    xb = xTr[i : i + batchSize]
                    yb = yTr[i : i + batchSize]
                    _trainAnalogBpBatch(bp, xb, yb, xbarBp, effDroop, lr=0.14)
                    _trainAnalogFfBatch(s1, xb, yb, xbarS1, effDroop, lr=0.55, isS2=False)
                    _trainAnalogFfBatch(s2, xb, yb, xbarS2, effDroop, lr=1.60, isS2=True)

            _, probsTe = _forwardAnalogBp(bp, xTe, xbarBp, effDroop)
            accBp = float(np.mean(np.argmax(probsTe, axis=-1) == yTe))
            accS1 = _evalAnalogFf(s1, xTe, yTe, xbarS1, effDroop)
            accS2 = _evalAnalogFf(s2, xTe, yTe, xbarS2, effDroop)
            accLists["BP_mismatched"].append(accBp)
            accLists["S1_cropOn"].append(accS1)
            accLists["S2_dopamine"].append(accS2)

        byMismatch[f"{sigmaVth:.2f}"] = {
            k: {"meanAcc": round(float(np.mean(v)), 4), "stdAcc": round(float(np.std(v)), 4)}
            for k, v in accLists.items()
        }
        if piRmsList:
            byMismatch[f"{sigmaVth:.2f}"]["meanPiTrimErrV"] = {"val": round(float(np.mean(piRmsList)), 4)}

    return {
        "seeds": list(seeds),
        "numLayers": numLayers,
        "adcBits": adcBits,
        "usePiTrim": usePiTrim,
        "bySigmaVth": byMismatch,
        "elapsedSec": round(time.perf_counter() - t0, 2),
    }


if __name__ == "__main__":
    report = runAnalogInLoopTrain()
    out = Path("artifacts/b3AnalogTrain.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
