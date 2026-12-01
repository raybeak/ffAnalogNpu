"""Stage S1 local Forward-Forward classifier with fixed crop skips and SymBa updates."""

from __future__ import annotations

import numpy as np

from ffAnalogNpu.core.layers import FixedCropSkip, classGroupGoodness, l2Normalize
from ffAnalogNpu.types import StepResult


class FfModelS1:
    """Layer 1 is full width; deeper layers fuse seeded raw/prev crops with a narrower stream."""

    def __init__(
        self,
        width=16,
        numLayers=2,
        numClasses=4,
        alpha=2.0,
        useCropSkip=True,
        seed=42,
        rawCropDim=2,
        prevCropDim=2,
    ):
        self.width = width
        self.numLayers = numLayers
        self.numClasses = numClasses
        self.alpha = alpha
        rng = np.random.default_rng(seed)
        self.weights: list[np.ndarray] = []
        self.biases: list[np.ndarray] = []
        self.skips: list[FixedCropSkip | None] = []
        for layerNum in range(1, numLayers + 1):
            skip = (
                None
                if layerNum == 1
                else FixedCropSkip(width, rawCropDim, prevCropDim, seed + layerNum, enabled=useCropSkip)
            )
            computeDim = width if skip is None else skip.computeDim
            self.weights.append(rng.normal(0.0, 1.0 / np.sqrt(width), (computeDim, width)))
            self.biases.append(np.zeros(computeDim))
            self.skips.append(skip)

    def _forwardTrace(self, x):
        x = np.asarray(x, dtype=np.float64)
        xRaw, hPrev = x, x
        xHats, hComps, hFulls = [], [], []
        for W, b, skip in zip(self.weights, self.biases, self.skips):
            xHat = l2Normalize(hPrev)
            hComp = np.maximum(xHat @ W.T + b, 0.0)
            hFull = skip.combine(xRaw, hPrev, hComp) if skip is not None else hComp
            xHats.append(xHat)
            hComps.append(hComp)
            hFulls.append(hFull)
            hPrev = hFull
        return xHats, hComps, hFulls

    def predict(self, x):
        _, hComps, _ = self._forwardTrace(x)
        g = np.sum([classGroupGoodness(h, self.numClasses) for h in hComps], axis=0)
        order = np.argsort(g)[::-1]
        probs = np.exp(g - g.max())
        probs /= probs.sum()
        return StepResult(int(order[0]), g, float(g[order[0]] - g[order[1]]), float(probs[order[0]]))

    def trainStep(self, x, trueClass, lr=0.05, rewardScore=None, layerScales=None):
        xHats, hComps, _ = self._forwardTrace(x)
        allClasses = np.arange(self.numClasses)
        losses = []
        for l, (xHat, hComp) in enumerate(zip(xHats, hComps)):
            g = classGroupGoodness(hComp, self.numClasses)
            gPos = float(g[trueClass])
            others = allClasses[allClasses != trueClass]
            negIdx = int(others[int(np.argmax(g[others]))])
            gNeg = float(g[negIdx])
            sig = 1.0 / (1.0 + np.exp(-np.clip(self.alpha * (gNeg - gPos), -30.0, 30.0)))
            scale = 1.0 if layerScales is None else float(layerScales[l])
            group = hComp.shape[-1] // self.numClasses
            for cls, sign in ((trueClass, 1.0), (negIdx, -1.0)):
                for i in range(cls * group, (cls + 1) * group):
                    self.weights[l][i] += lr * sign * sig * scale * xHat
                    self.biases[l][i] += lr * sign * sig * scale
            losses.append(np.logaddexp(0.0, self.alpha * (gNeg - gPos)))
        return float(np.mean(losses))

    def getHiddenActivations(self, xBatch):
        _, _, hFulls = self._forwardTrace(np.atleast_2d(np.asarray(xBatch, dtype=np.float64)))
        return hFulls
