"""Interactive & CLI depth probe with dataset, analog twin, and crop-ratio axes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from ffAnalogNpu.core.layers import classGroupGoodness, effectiveRank, l2Normalize
from ffAnalogNpu.core.models import (
    BpMlpBaseline,
    FfModelS1,
    FfModelS2,
    FfModelS3,
    makeInputProjector,
)
from ffAnalogNpu.core.readmeUpdater import updateReadmeWithResult
from ffAnalogNpu.sim.analogMac import AnalogMacConfig, UnipolarMosfetCrossbar4x4
from llmCalibratorSim.driftEnv import SyntheticClusterDataset


def _parseBoolInput(raw: str, default: bool) -> bool:
    val = raw.strip().lower()
    if not val:
        return default
    if val in {"1", "true", "t", "yes", "y", "on"}:
        return True
    if val in {"0", "false", "f", "no", "n", "off"}:
        return False
    raise ValueError(f"Invalid boolean input: {raw!r}")


def _makeSpiralData(
    n: int, seed: int, numClasses: int = 4, projSeed: int = 777
) -> tuple[np.ndarray, np.ndarray]:
    """Nonlinear 4-class spiral embedded into 16D via fixed orthonormal lift."""
    rng = np.random.default_rng(seed)
    perClass = n // numClasses
    xs2, ys = [], []
    for c in range(numClasses):
        r = np.linspace(0.15, 1.0, perClass)
        theta = r * 4.5 + c * (2.0 * np.pi / numClasses) + rng.normal(0.0, 0.22, size=perClass)
        pts = np.stack([r * np.cos(theta), r * np.sin(theta)], axis=1)
        xs2.append(pts)
        ys.append(np.full(perClass, c, dtype=np.int64))
    x2 = np.concatenate(xs2, axis=0)
    y = np.concatenate(ys, axis=0)
    lift = makeInputProjector(16, 2, seed=projSeed)  # (2, 16) shared across train/test splits
    # Nonlinear lift: [x2 @ lift] + radial squared features
    x16 = x2 @ lift + 0.35 * ((x2 ** 2) @ lift)
    perm = rng.permutation(len(y))
    return x16[perm], y[perm]


def _loadDataset(dataset: str, nTrain: int, nTest: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if dataset == "spiral":
        xTr, yTr = _makeSpiralData(nTrain, seed, projSeed=seed + 333)
        xTe, yTe = _makeSpiralData(nTest, seed + 9000, projSeed=seed + 333)
        return xTr, yTr, xTe, yTe
    trainEnv = SyntheticClusterDataset(seed=seed)
    testEnv = SyntheticClusterDataset(seed=seed)
    testEnv.rng = np.random.default_rng(seed + 9000)
    tr = trainEnv.sampleBatch(nTrain, 0, "none")
    teScenario = "subgroup_drift" if dataset == "drift" else "none"
    teStep = 220 if dataset == "drift" else 0
    te = testEnv.sampleBatch(nTest, teStep, teScenario)
    proj = makeInputProjector(32, 16, seed=seed)
    xTr = np.stack([proj @ s.x for s in tr], axis=0)
    yTr = np.array([s.trueCatIdx for s in tr], dtype=np.int64)
    xTe = np.stack([proj @ s.x for s in te], axis=0)
    yTe = np.array([s.trueCatIdx for s in te], dtype=np.int64)
    return xTr, yTr, xTe, yTe


def _predictAnalogModel(model: Any, x: np.ndarray, xbar: UnipolarMosfetCrossbar4x4, isBp: bool) -> int:
    if isBp:
        h = np.asarray(x, dtype=np.float64)
        for W, b in zip(model._W, model._b):
            pre, _ = xbar.matmulTiled(h, W)
            h = np.maximum(pre + b, 0.0)
        logits = model._Wout @ h + model._bout
        return int(np.argmax(logits))
    xRaw = np.asarray(x, dtype=np.float64)
    hPrev = xRaw
    gTotal = np.zeros(model.numClasses, dtype=np.float64)
    for W, b, skip in zip(model.weights, model.biases, model.skips):
        xHat = l2Normalize(hPrev)
        pre, _ = xbar.matmulTiled(xHat, W)
        hComp = np.maximum(pre + b, 0.0)
        hFull = skip.combine(xRaw, hPrev, hComp) if skip is not None else hComp
        gTotal += classGroupGoodness(hComp, model.numClasses)
        hPrev = hFull
    return int(np.argmax(gTotal))


def _bpTrainStep(model: BpMlpBaseline, x: np.ndarray, y: int, lr: float, clip: bool) -> None:
    hs, probs = model._forward(x)
    dLogits = probs.copy()
    dLogits[y] -= 1.0
    dh = model._Wout.T @ dLogits
    dWout = np.outer(dLogits, hs[-1])
    dbout = dLogits
    if clip:
        dWout = np.clip(dWout, -1.0, 1.0)
        dbout = np.clip(dbout, -1.0, 1.0)
    model._Wout -= lr * dWout
    model._bout -= lr * dbout
    for i in range(model.numLayers - 1, -1, -1):
        dPre = dh * (hs[i] > 0.0)
        if clip:
            dPre = np.clip(dPre, -1.0, 1.0)
        dh = model._W[i].T @ dPre
        hPrev = x if i == 0 else hs[i - 1]
        dW = np.outer(dPre, hPrev)
        if clip:
            dW = np.clip(dW, -1.0, 1.0)
        model._W[i] -= lr * dW
        model._b[i] -= lr * dPre


def _probeSingle(
    model: Any,
    xTr: np.ndarray,
    yTr: np.ndarray,
    xTe: np.ndarray,
    yTe: np.ndarray,
    lr: float,
    epochs: int,
    bestEpoch: bool,
    clip: bool,
    xbar: UnipolarMosfetCrossbar4x4 | None,
    isBp: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    bestAcc, bestEp, bestRank = -1.0, 0, 0.0
    finalAcc, finalRank = 0.0, 0.0
    for ep in range(1, epochs + 1):
        for x, y in zip(xTr, yTr):
            if isBp:
                _bpTrainStep(model, x, int(y), lr, clip)
            else:
                model.trainStep(x, int(y), lr=lr)
        if clip and not isBp:
            for idx in range(len(model.weights)):
                model.weights[idx] = np.clip(model.weights[idx], -5.0, 5.0)
                model.biases[idx] = np.clip(model.biases[idx], -5.0, 5.0)
        if bestEpoch or ep == epochs:
            if xbar is None:
                acc = sum(1 for x, y in zip(xTe, yTe) if model.predict(x).predClass == int(y)) / len(yTe)
            else:
                acc = sum(1 for x, y in zip(xTe, yTe) if _predictAnalogModel(model, x, xbar, isBp) == int(y)) / len(yTe)
            rank = min(effectiveRank(h) for h in model.getHiddenActivations(xTe))
            finalAcc, finalRank = float(acc), float(rank)
            if acc > bestAcc:
                bestAcc, bestEp, bestRank = float(acc), ep, float(rank)
    elapsedMs = (time.perf_counter() - t0) * 1000.0
    res: dict[str, Any] = {
        "finalAcc": round(finalAcc, 4),
        "finalMinRank": round(finalRank, 3),
        "elapsedMs": round(elapsedMs, 2),
    }
    if bestEpoch:
        res["bestAcc"] = round(bestAcc, 4)
        res["bestEpoch"] = bestEp
        res["bestMinRank"] = round(bestRank, 3)
    return res


def runDepthProbe(
    numLayers: int = 16,
    bestEpoch: bool = True,
    clip: bool = True,
    dataset: str = "cluster",
    analog: bool = False,
    adcBits: int = 10,
    sigmaVth: float = 0.10,
    rawCrop: int = 2,
    prevCrop: int = 2,
    seed: int = 42,
    nTrain: int = 240,
    nTest: int = 120,
    epochs: int = 6,
) -> dict[str, Any]:
    """Run depth probe across dataset, analog crossbar, and crop-ratio axes."""
    if numLayers < 1:
        raise ValueError("L must be >= 1")
    if dataset not in {"cluster", "spiral", "drift"}:
        raise ValueError(f"Unsupported dataset: {dataset}")
    computeDim = 16 - rawCrop - prevCrop
    if computeDim < 4 or computeDim % 4 != 0:
        raise ValueError(f"16 - rawCrop - prevCrop ({computeDim}) must be >= 4 and divisible by 4")

    xTr, yTr, xTe, yTe = _loadDataset(dataset, nTrain, nTest, seed)
    xbar = (
        UnipolarMosfetCrossbar4x4(AnalogMacConfig(adcBits=adcBits, sigmaVthFrac=sigmaVth), seed=seed)
        if analog
        else None
    )

    models: list[tuple[str, Any, float, int, bool]] = [
        ("BP", BpMlpBaseline(16, numLayers, 4, seed), 0.05, epochs, True),
        ("S1_cropOff", FfModelS1(16, numLayers, 4, 2.0, False, seed, rawCrop, prevCrop), 0.06, epochs, False),
        ("S1_cropOn", FfModelS1(16, numLayers, 4, 2.0, True, seed, rawCrop, prevCrop), 0.06, epochs, False),
        ("S2_dopamine", FfModelS2(16, numLayers, 4, 2.0, True, seed, rawCrop, prevCrop), 0.08, epochs, False),
        ("S3_perturb", FfModelS3(16, numLayers, 4, 0.08, True, seed, rawCrop, prevCrop), 0.06, epochs * 2, False),
    ]
    results = {
        name: _probeSingle(m, xTr, yTr, xTe, yTe, lr, ep, bestEpoch, clip, xbar, isBp)
        for name, m, lr, ep, isBp in models
    }
    return {
        "L": numLayers,
        "bestEpoch": bestEpoch,
        "clip": clip,
        "dataset": dataset,
        "analog": analog,
        "adcBits": adcBits if analog else None,
        "sigmaVth": sigmaVth if analog else None,
        "crop": {"raw": rawCrop, "prev": prevCrop, "compute": computeDim},
        "seed": seed,
        "models": results,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Interactive/CLI depth probe for ffAnalogNpu.")
    parser.add_argument("-L", "--layers", type=int, default=None, help="Number of layers L (int)")
    parser.add_argument("--best-epoch", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--clip", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--dataset", choices=["cluster", "spiral", "drift"], default=None)
    parser.add_argument("--analog", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--adc-bits", type=int, default=10)
    parser.add_argument("--sigma-vth", type=float, default=0.10)
    parser.add_argument("--raw-crop", type=int, default=2)
    parser.add_argument("--prev-crop", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--update-readme", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--readme-path", type=Path, default=None)
    args = parser.parse_args(argv)

    numLayers = args.layers if args.layers is not None else int(input("L (int, e.g. 128) [16]: ").strip() or "16")
    bestEp = args.best_epoch if args.best_epoch is not None else _parseBoolInput(input("best-epoch (bool) [true]: "), True)
    clip = args.clip if args.clip is not None else _parseBoolInput(input("clip (bool) [true]: "), True)
    dataset = args.dataset if args.dataset is not None else (input("dataset (cluster|spiral|drift) [cluster]: ").strip() or "cluster")
    analog = args.analog if args.analog is not None else _parseBoolInput(input("analog (bool) [false]: "), False)

    out = runDepthProbe(
        numLayers=numLayers,
        bestEpoch=bestEp,
        clip=clip,
        dataset=dataset,
        analog=analog,
        adcBits=args.adc_bits,
        sigmaVth=args.sigma_vth,
        rawCrop=args.raw_crop,
        prevCrop=args.prev_crop,
        epochs=args.epochs,
    )
    if args.update_readme:
        updateReadmeWithResult(out, readmePath=args.readme_path)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
