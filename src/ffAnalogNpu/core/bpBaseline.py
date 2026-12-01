"""Backpropagation Pre-RMSNorm Residual MLP baseline with L2 gradient-norm clipping."""

from __future__ import annotations

import numpy as np

from ffAnalogNpu.types import CanonicalConfig, StepResult

_CFG = CanonicalConfig()


def _rmsNorm(x: np.ndarray, eps: float = 1e-8) -> tuple[np.ndarray, np.ndarray]:
    """Normalize along the last axis by root-mean-square and return (xNorm, rms)."""
    rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return x / rms, rms


def _clipNorm(arr: np.ndarray, maxNorm: float) -> np.ndarray:
    """Scale tensor down if its L2 norm exceeds maxNorm."""
    norm = float(np.linalg.norm(arr))
    if norm > maxNorm:
        return arr * (maxNorm / (norm + 1e-12))
    return arr


def makeInputProjector(inDim: int = 32, outDim: int = 16, seed: int = 42) -> np.ndarray:
    """Seeded projector of shape (outDim, inDim) with orthonormal rows (P @ P.T == I)."""
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.standard_normal((inDim, outDim)))
    return np.ascontiguousarray(q.T)


class BpMlpBaseline:
    """Pre-RMSNorm Residual BP reference model conforming to ClassifierProtocol."""

    def __init__(
        self,
        width: int = 16,
        numLayers: int = 2,
        numClasses: int = 4,
        seed: int = 42,
        inDim: int | None = None,
        maxGradNorm: float = 1.0,
    ) -> None:
        self.width = width
        self.numLayers = numLayers
        self.numClasses = numClasses
        self.resScale = 1.0 / np.sqrt(max(numLayers, 1))
        self.maxGradNorm = maxGradNorm
        effectiveInDim = width if inDim is None else inDim
        rng = np.random.default_rng(seed)
        self._W = [rng.standard_normal((width, effectiveInDim)) * np.sqrt(2.0 / effectiveInDim)]
        self._b = [np.zeros(width)]
        for _ in range(numLayers - 1):
            self._W.append(rng.standard_normal((width, width)) * np.sqrt(2.0 / width))
            self._b.append(np.zeros(width))
        self._Wout = rng.standard_normal((numClasses, width)) / np.sqrt(width)
        self._bout = np.zeros(numClasses)

    def _forwardWithCache(
        self, x: np.ndarray
    ) -> tuple[list[np.ndarray], np.ndarray, list[tuple[np.ndarray, np.ndarray, np.ndarray, bool]]]:
        """Return (residual block outputs, softmax probs, per-layer backward cache)."""
        h = np.asarray(x, dtype=np.float64)
        hs: list[np.ndarray] = []
        caches: list[tuple[np.ndarray, np.ndarray, np.ndarray, bool]] = []
        for W, b in zip(self._W, self._b):
            hNorm, rms = _rmsNorm(h)
            act = np.maximum(W @ hNorm + b, 0.0)
            hasSkip = h.shape[-1] == W.shape[0]
            hOut = (h + self.resScale * act) if hasSkip else act
            caches.append((hNorm, rms, act, hasSkip))
            hs.append(hOut)
            h = hOut
        logits = self._Wout @ h + self._bout
        logits -= logits.max()
        probs = np.exp(logits) / np.exp(logits).sum()
        return hs, probs, caches

    def _forward(self, x: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
        """Return (block output activations per layer, softmax probabilities)."""
        hs, probs, _ = self._forwardWithCache(x)
        return hs, probs

    def predict(self, x: np.ndarray) -> StepResult:
        """Single-pass inference on one sample; classGoodness carries softmax probs."""
        _, probs = self._forward(np.asarray(x, dtype=np.float64))
        top = np.sort(probs)[::-1]
        return StepResult(
            predClass=int(np.argmax(probs)),
            classGoodness=probs,
            margin=float(top[0] - (top[1] if top.size > 1 else 0.0)),
            confidence=float(top[0]),
        )

    def trainStep(
        self,
        x: np.ndarray,
        trueClass: int,
        lr: float = 0.05,
        rewardScore: float | None = None,
        clipGrad: bool = True,
    ) -> float:
        """Exact analytical backprop through Pre-RMSNorm residual blocks with optional L2 norm clipping."""
        del rewardScore  # BP baseline uses label gradients only; reward is ignored.
        x = np.asarray(x, dtype=np.float64)
        hs, probs, caches = self._forwardWithCache(x)
        loss = float(-np.log(max(probs[trueClass], 1e-12)))
        dLogits = probs.copy()
        dLogits[trueClass] -= 1.0
        dh = self._Wout.T @ dLogits
        dWout = np.outer(dLogits, hs[-1])
        dbout = dLogits
        if clipGrad:
            dWout = _clipNorm(dWout, self.maxGradNorm)
            dbout = _clipNorm(dbout, self.maxGradNorm)
            dh = _clipNorm(dh, 5.0)
        self._Wout -= lr * dWout
        self._bout -= lr * dbout
        for i in range(self.numLayers - 1, -1, -1):
            hNorm, rms, act, hasSkip = caches[i]
            dAct = (dh * self.resScale) if hasSkip else dh
            dPre = dAct * (act > 0.0)
            dW = np.outer(dPre, hNorm)
            db = dPre
            dHNorm = self._W[i].T @ dPre
            dHIn = (dHNorm - hNorm * np.mean(dHNorm * hNorm)) / rms
            if clipGrad:
                dW = _clipNorm(dW, self.maxGradNorm)
                db = _clipNorm(db, self.maxGradNorm)
                dHIn = _clipNorm(dHIn, 5.0)
            dh = _clipNorm(dh + dHIn, 5.0) if (hasSkip and clipGrad) else ((dh + dHIn) if hasSkip else dHIn)
            self._W[i] -= lr * dW
            self._b[i] -= lr * db
        return loss

    def getHiddenActivations(self, xBatch: np.ndarray) -> list[np.ndarray]:
        """Residual block output activations [B, width] for each hidden layer."""
        h = np.atleast_2d(np.asarray(xBatch, dtype=np.float64))
        hs: list[np.ndarray] = []
        for W, b in zip(self._W, self._b):
            hNorm, _ = _rmsNorm(h)
            act = np.maximum(hNorm @ W.T + b, 0.0)
            hasSkip = h.shape[-1] == W.shape[0]
            h = (h + self.resScale * act) if hasSkip else act
            hs.append(h)
        return hs
