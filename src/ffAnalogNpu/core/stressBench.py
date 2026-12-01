"""Unit B2 stress benchmarks: Fair BP(Adam) vs S1/S2/S3 on Spiral & Continuous Regression."""

from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np

from ffAnalogNpu.core.depthProbe import _makeSpiralData
from ffAnalogNpu.core.ffDopamine import FfModelS3
from ffAnalogNpu.core.layers import classGroupGoodness, depthLogScale, l2Normalize
from ffAnalogNpu.core.models import FfModelS1, FfModelS2
from ffAnalogNpu.types import StepResult


class BpAdamBaseline:
    """Fair BP reference with He-init and Adam for classification or MSE regression."""

    def __init__(
        self,
        width: int = 16,
        numLayers: int = 2,
        outDim: int = 4,
        task: str = "classification",
        seed: int = 42,
    ) -> None:
        self.width = width
        self.numLayers = numLayers
        self.outDim = outDim
        self.task = task
        rng = np.random.default_rng(seed)
        self._W = [rng.standard_normal((width, width)) * np.sqrt(2.0 / width) for _ in range(numLayers)]
        self._b = [np.zeros(width, dtype=np.float64) for _ in range(numLayers)]
        self._Wout = rng.standard_normal((outDim, width)) / np.sqrt(width)
        self._bout = np.zeros(outDim, dtype=np.float64)
        self._params = [*self._W, *self._b, self._Wout, self._bout]
        self._m = [np.zeros_like(p) for p in self._params]
        self._v = [np.zeros_like(p) for p in self._params]
        self._t = 0

    def _forward(self, x: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
        h = np.asarray(x, dtype=np.float64)
        hs: list[np.ndarray] = []
        for W, b in zip(self._W, self._b):
            h = np.maximum(W @ h + b, 0.0)
            hs.append(h)
        out = self._Wout @ h + self._bout
        return hs, out

    def predict(self, x: np.ndarray) -> StepResult:
        _, logits = self._forward(x)
        if self.task == "regression":
            return StepResult(0, logits, 0.0, 1.0)
        shifted = logits - logits.max()
        probs = np.exp(shifted) / np.exp(shifted).sum()
        top = np.sort(probs)[::-1]
        return StepResult(
            int(np.argmax(probs)),
            probs,
            float(top[0] - (top[1] if top.size > 1 else 0.0)),
            float(top[0]),
        )

    def predictVector(self, x: np.ndarray) -> np.ndarray:
        _, out = self._forward(x)
        return out

    def trainStep(
        self,
        x: np.ndarray,
        target: int | np.ndarray,
        lr: float = 0.01,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> float:
        xArr = np.asarray(x, dtype=np.float64)
        hs, out = self._forward(xArr)
        if self.task == "regression":
            yVec = np.asarray(target, dtype=np.float64)
            diff = out - yVec
            loss = float(np.mean(diff ** 2))
            dOut = (2.0 / self.outDim) * diff
        else:
            yIdx = int(target)
            shifted = out - out.max()
            probs = np.exp(shifted) / np.exp(shifted).sum()
            loss = float(-np.log(max(probs[yIdx], 1e-12)))
            dOut = probs.copy()
            dOut[yIdx] -= 1.0

        gradsW: list[np.ndarray] = [np.empty(0)] * self.numLayers
        gradsB: list[np.ndarray] = [np.empty(0)] * self.numLayers
        gWout = np.outer(dOut, hs[-1])
        gbout = dOut
        dh = self._Wout.T @ dOut
        for i in range(self.numLayers - 1, -1, -1):
            dPre = dh * (hs[i] > 0.0)
            dh = self._W[i].T @ dPre
            hPrev = xArr if i == 0 else hs[i - 1]
            gradsW[i] = np.outer(dPre, hPrev)
            gradsB[i] = dPre

        grads = [*gradsW, *gradsB, gWout, gbout]
        self._t += 1
        for idx, (p, g) in enumerate(zip(self._params, grads)):
            self._m[idx] = beta1 * self._m[idx] + (1.0 - beta1) * g
            self._v[idx] = beta2 * self._v[idx] + (1.0 - beta2) * (g ** 2)
            mHat = self._m[idx] / (1.0 - beta1 ** self._t)
            vHat = self._v[idx] / (1.0 - beta2 ** self._t)
            p -= lr * mHat / (np.sqrt(vHat) + eps)
        return loss


class FfModelS3Scheduled(FfModelS3):
    """S3 Two-Point Antithetic Perturbation with cosine sigma decay, momentum, and regression."""

    def __init__(
        self,
        width: int = 16,
        numLayers: int = 2,
        numClasses: int = 4,
        sigmaStart: float = 0.12,
        sigmaEnd: float = 0.02,
        momentum: float = 0.8,
        task: str = "classification",
        useCropSkip: bool = True,
        seed: int = 42,
    ) -> None:
        super().__init__(
            width=width,
            numLayers=numLayers,
            numClasses=numClasses,
            sigmaXi=sigmaStart,
            useCropSkip=useCropSkip,
            seed=seed,
        )
        self.sigmaStart = sigmaStart
        self.sigmaEnd = sigmaEnd
        self.momentum = momentum
        self.task = task
        rng = np.random.default_rng(seed + 888)
        self._Wreg = rng.normal(0.0, 0.25, size=(numClasses, width))
        self._breg = np.zeros(numClasses, dtype=np.float64)
        self._momW = [np.zeros_like(w) for w in self.weights]
        self._momB = [np.zeros_like(b) for b in self.biases]
        self._momWreg = np.zeros_like(self._Wreg)
        self._momBreg = np.zeros_like(self._breg)

    def setProgress(self, frac: float) -> None:
        f = float(np.clip(frac, 0.0, 1.0))
        self.sigmaXi = self.sigmaEnd + 0.5 * (self.sigmaStart - self.sigmaEnd) * (1.0 + math.cos(math.pi * f))

    def predictVector(self, x: np.ndarray) -> np.ndarray:
        _, _, hFulls = self._forwardTrace(x)
        return self._Wreg @ hFulls[-1] + self._breg

    def _evalTaskWithXi(
        self,
        x: np.ndarray,
        target: int | np.ndarray,
        xis: list[np.ndarray],
        xiReg: np.ndarray | None,
        sign: float,
    ) -> tuple[float, list[np.ndarray], np.ndarray]:
        xRaw = np.asarray(x, dtype=np.float64)
        hPrev = xRaw
        xHats: list[np.ndarray] = []
        gTotal = np.zeros(self.numClasses, dtype=np.float64)
        for l in range(self.numLayers):
            xHat = l2Normalize(hPrev)
            xHats.append(xHat)
            pre = self.weights[l] @ xHat + self.biases[l] + sign * xis[l]
            hComp = np.maximum(pre, 0.0)
            skip = self.skips[l]
            hFull = skip.combine(xRaw, hPrev, hComp) if skip is not None else hComp
            gTotal += classGroupGoodness(hComp, self.numClasses)
            hPrev = hFull
        if self.task == "regression":
            yHat = self._Wreg @ hPrev + self._breg + (sign * xiReg if xiReg is not None else 0.0)
            yTrue = np.asarray(target, dtype=np.float64)
            reward = -float(np.mean((yHat - yTrue) ** 2))
            return reward, xHats, hPrev
        yIdx = int(target)
        margin = gTotal[yIdx] - float(np.max(np.delete(gTotal, yIdx)))
        return float(margin), xHats, hPrev

    def trainStep(
        self,
        x: np.ndarray,
        target: int | np.ndarray,
        lr: float = 0.05,
        rewardScore: float | None = None,
    ) -> float:
        del rewardScore
        xis = [self._rng.normal(0.0, self.sigmaXi, size=b.shape) for b in self.biases]
        xiReg = self._rng.normal(0.0, self.sigmaXi, size=self._breg.shape) if self.task == "regression" else None
        rPos, xHats, hLastHat = self._evalTaskWithXi(x, target, xis, xiReg, +1.0)
        rNeg, _, _ = self._evalTaskWithXi(x, target, xis, xiReg, -1.0)
        diff = rPos - rNeg
        self._rStd = 0.95 * self._rStd + 0.05 * abs(diff)
        m = math.tanh(diff / (self._rStd + 1e-6))
        self.lastDopamine = float(m)

        for l in range(self.numLayers):
            scale = depthLogScale(l + 1, self.numLayers) * m
            dW = scale * np.outer(xis[l], xHats[l])
            norm = float(np.linalg.norm(dW))
            if norm > 1.0:
                dW /= norm
            self._momW[l] = self.momentum * self._momW[l] + (1.0 - self.momentum) * dW
            self._momB[l] = self.momentum * self._momB[l] + (1.0 - self.momentum) * np.clip(scale * xis[l], -1.0, 1.0)
            self.weights[l] += lr * self._momW[l]
            self.biases[l] += lr * self._momB[l]

        if self.task == "regression" and xiReg is not None:
            # Finite-difference reward scaling keeps linear readout step proportional to MSE slope
            slope = float(np.clip(diff / (2.0 * max(self.sigmaXi, 1e-4)), -3.0, 3.0))
            dWreg = slope * np.outer(xiReg / max(self.sigmaXi, 1e-4), hLastHat)
            normR = float(np.linalg.norm(dWreg))
            if normR > 3.0:
                dWreg = (dWreg / normR) * 3.0
            self._momWreg = self.momentum * self._momWreg + (1.0 - self.momentum) * dWreg
            self._momBreg = self.momentum * self._momBreg + (1.0 - self.momentum) * np.clip(
                slope * (xiReg / max(self.sigmaXi, 1e-4)), -3.0, 3.0
            )
            self._Wreg += lr * 0.8 * self._momWreg
            self._breg += lr * 0.8 * self._momBreg
        return float(-0.5 * (rPos + rNeg))


def _makeRegressionData(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 1.0, size=(n, 16))
    x = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)
    wTrue = np.random.default_rng(777).normal(0.0, 0.9, size=(4, 16))
    y = np.sin(x @ wTrue.T) + 0.4 * (x[:, :4] ** 2)
    return x, y


def runStageB2StressBench(
    seeds: tuple[int, ...] = (42, 101, 202),
    spiralEpochs: int = 24,
    regEpochs: int = 32,
) -> dict[str, Any]:
    """Run 3-seed hard nonlinear spiral and continuous regression benchmarks."""
    spiralScores: dict[str, list[float]] = {"BP_Adam": [], "S1_cropOn": [], "S2_dopamine": [], "S3_scheduled": []}
    regMse: dict[str, list[tuple[float, float]]] = {"BP_Adam": [], "S3_scheduled": []}

    for seed in seeds:
        xTr, yTr = _makeSpiralData(320, seed, projSeed=seed + 333)
        xTe, yTe = _makeSpiralData(160, seed + 9000, projSeed=seed + 333)

        bp = BpAdamBaseline(16, 4, 4, "classification", seed=seed)
        s1 = FfModelS1(16, 4, 4, 2.0, True, seed=seed)
        s2 = FfModelS2(16, 4, 4, 2.0, True, seed=seed)
        s3 = FfModelS3Scheduled(16, 4, 4, 0.12, 0.02, 0.8, "classification", True, seed=seed)

        for ep in range(spiralEpochs):
            s3.setProgress(ep / max(spiralEpochs - 1, 1))
            for x, y in zip(xTr, yTr):
                bp.trainStep(x, int(y), lr=0.008)
                s1.trainStep(x, int(y), lr=0.05)
                s2.trainStep(x, int(y), lr=0.07)
                s3.trainStep(x, int(y), lr=0.08)

        for name, m in (("BP_Adam", bp), ("S1_cropOn", s1), ("S2_dopamine", s2), ("S3_scheduled", s3)):
            acc = sum(1 for x, y in zip(xTe, yTe) if m.predict(x).predClass == int(y)) / len(yTe)
            spiralScores[name].append(float(acc))

        # Continuous 4D nonlinear regression
        rxTr, ryTr = _makeRegressionData(320, seed)
        rxTe, ryTe = _makeRegressionData(120, seed + 5000)
        bpReg = BpAdamBaseline(16, 2, 4, "regression", seed=seed)
        s3Reg = FfModelS3Scheduled(16, 2, 4, 0.14, 0.02, 0.8, "regression", True, seed=seed)

        bpInitMse = float(np.mean([(bpReg.predictVector(x) - y) ** 2 for x, y in zip(rxTe, ryTe)]))
        s3InitMse = float(np.mean([(s3Reg.predictVector(x) - y) ** 2 for x, y in zip(rxTe, ryTe)]))

        for ep in range(regEpochs):
            s3Reg.setProgress(ep / max(regEpochs - 1, 1))
            for x, y in zip(rxTr, ryTr):
                bpReg.trainStep(x, y, lr=0.01)
                s3Reg.trainStep(x, y, lr=0.06)

        bpFinalMse = float(np.mean([(bpReg.predictVector(x) - y) ** 2 for x, y in zip(rxTe, ryTe)]))
        s3FinalMse = float(np.mean([(s3Reg.predictVector(x) - y) ** 2 for x, y in zip(rxTe, ryTe)]))
        regMse["BP_Adam"].append((bpInitMse, bpFinalMse))
        regMse["S3_scheduled"].append((s3InitMse, s3FinalMse))

    spiralSummary = {
        k: {"meanAcc": round(float(np.mean(v)), 4), "stdAcc": round(float(np.std(v)), 4)}
        for k, v in spiralScores.items()
    }
    regSummary: dict[str, dict[str, float]] = {}
    for k, pairs in regMse.items():
        initMean = float(np.mean([p[0] for p in pairs]))
        finalMean = float(np.mean([p[1] for p in pairs]))
        redPct = ((initMean - finalMean) / max(initMean, 1e-8)) * 100.0
        regSummary[k] = {
            "initMse": round(initMean, 4),
            "finalMse": round(finalMean, 4),
            "mseReductionPct": round(redPct, 2),
        }
    return {"seeds": list(seeds), "spiral_L4": spiralSummary, "regression_L2": regSummary}


if __name__ == "__main__":
    t0 = time.perf_counter()
    report = runStageB2StressBench()
    report["elapsedSec"] = round(time.perf_counter() - t0, 2)
    out = Path("artifacts/b2StressBench.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
