"""S2 dopamine-gated FF and S3 perturb-measure (ES) FF model variants."""

from __future__ import annotations

import math

import numpy as np

from ffAnalogNpu.core.ffS1 import FfModelS1
from ffAnalogNpu.core.layers import classGroupGoodness, depthLogScale, l2Normalize


class FfModelS2(FfModelS1):
    """Forward-Forward with global reward-scaled dopamine per layer depth."""

    def __init__(
        self,
        width: int = 16,
        numLayers: int = 2,
        numClasses: int = 4,
        alpha: float = 2.0,
        useCropSkip: bool = True,
        seed: int = 42,
        rawCropDim: int = 2,
        prevCropDim: int = 2,
    ) -> None:
        super().__init__(
            width=width,
            numLayers=numLayers,
            numClasses=numClasses,
            alpha=alpha,
            useCropSkip=useCropSkip,
            seed=seed,
            rawCropDim=rawCropDim,
            prevCropDim=prevCropDim,
        )
        self.emaReward = 0.25
        self.lastDopamine = 0.75

    def trainStep(
        self,
        x: np.ndarray,
        trueClass: int,
        lr: float = 0.05,
        rewardScore: float | None = None,
    ) -> float:
        if rewardScore is not None:
            r = float(rewardScore)
        else:
            r = 1.0 if self.predict(x).predClass == trueClass else 0.0
        self.emaReward = 0.9 * self.emaReward + 0.1 * r
        m = float(np.clip(1.0 - self.emaReward, 0.05, 1.0))
        self.lastDopamine = m
        scales = [depthLogScale(l, self.numLayers) * m for l in range(1, self.numLayers + 1)]
        return super().trainStep(x, trueClass, lr=lr, layerScales=scales)


class FfModelS3(FfModelS1):
    """Node-perturbation evolution-strategy FF: sign-symmetric xi probes."""

    def __init__(
        self,
        width: int = 16,
        numLayers: int = 2,
        numClasses: int = 4,
        sigmaXi: float = 0.08,
        useCropSkip: bool = True,
        seed: int = 42,
        rawCropDim: int = 2,
        prevCropDim: int = 2,
    ) -> None:
        super().__init__(
            width=width,
            numLayers=numLayers,
            numClasses=numClasses,
            useCropSkip=useCropSkip,
            seed=seed,
            rawCropDim=rawCropDim,
            prevCropDim=prevCropDim,
        )
        self.sigmaXi = sigmaXi
        self.lastDopamine = 0.0
        self._rng = np.random.default_rng(seed + 777)
        self._rStd = 0.1

    def _evalWithXi(
        self, x: np.ndarray, trueClass: int, xis: list[np.ndarray], sign: float
    ) -> tuple[float, list[np.ndarray]]:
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
        margin = gTotal[trueClass] - float(np.max(np.delete(gTotal, trueClass)))
        return float(margin), xHats

    def trainStep(
        self,
        x: np.ndarray,
        trueClass: int,
        lr: float = 0.05,
        rewardScore: float | None = None,
    ) -> float:
        xis = [self._rng.normal(0.0, self.sigmaXi, size=b.shape) for b in self.biases]
        rPos, xHats = self._evalWithXi(x, trueClass, xis, +1.0)
        rNeg, _ = self._evalWithXi(x, trueClass, xis, -1.0)
        diff = rPos - rNeg
        self._rStd = 0.95 * self._rStd + 0.05 * abs(diff)
        m = math.tanh(diff / (self._rStd + 1e-6))
        self.lastDopamine = float(m)
        for l in range(self.numLayers):
            scale = depthLogScale(l + 1, self.numLayers) * m
            dW = scale * np.outer(xis[l], xHats[l])
            norm = float(np.linalg.norm(dW))
            if norm > 1.0:
                dW = dW / norm
            self.weights[l] += lr * dW
            self.biases[l] += lr * np.clip(scale * xis[l], -1.0, 1.0)
        return float(-0.5 * (rPos + rNeg))
