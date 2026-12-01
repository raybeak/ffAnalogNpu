"""Backpropagation MLP baseline: ReLU hidden layers + softmax CE head with exact backprop."""

from __future__ import annotations

import numpy as np

from ffAnalogNpu.types import CanonicalConfig, StepResult

_CFG = CanonicalConfig()


def makeInputProjector(inDim: int = 32, outDim: int = 16, seed: int = 42) -> np.ndarray:
    """Seeded projector of shape (outDim, inDim) with orthonormal rows (P @ P.T == I)."""
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.standard_normal((inDim, outDim)))
    return np.ascontiguousarray(q.T)


class BpMlpBaseline:
    """Standard BP reference model conforming to ClassifierProtocol."""

    def __init__(self, width: int = 16, numLayers: int = 2, numClasses: int = 4,
                 seed: int = 42, inDim: int | None = None) -> None:
        self.width = width
        self.numLayers = numLayers
        self.numClasses = numClasses
        effectiveInDim = width if inDim is None else inDim
        rng = np.random.default_rng(seed)
        self._W = [rng.standard_normal((width, effectiveInDim)) * np.sqrt(2.0 / effectiveInDim)]
        self._b = [np.zeros(width)]
        for _ in range(numLayers - 1):
            self._W.append(rng.standard_normal((width, width)) * np.sqrt(2.0 / width))
            self._b.append(np.zeros(width))
        self._Wout = rng.standard_normal((numClasses, width)) / np.sqrt(width)
        self._bout = np.zeros(numClasses)

    def _forward(self, x: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
        """Return (post-ReLU hidden activations per layer, softmax probabilities)."""
        h = np.asarray(x, dtype=np.float64)
        hs: list[np.ndarray] = []
        for W, b in zip(self._W, self._b):
            h = np.maximum(W @ h + b, 0.0)
            hs.append(h)
        logits = self._Wout @ h + self._bout
        logits -= logits.max()
        probs = np.exp(logits) / np.exp(logits).sum()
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

    def trainStep(self, x: np.ndarray, trueClass: int, lr: float = 0.05,
                  rewardScore: float | None = None) -> float:
        """One exact analytical backprop SGD step; returns the CE loss."""
        del rewardScore  # BP baseline uses label gradients only; reward is ignored.
        x = np.asarray(x, dtype=np.float64)
        hs, probs = self._forward(x)
        loss = float(-np.log(max(probs[trueClass], 1e-12)))
        dLogits = probs.copy()
        dLogits[trueClass] -= 1.0
        dh = self._Wout.T @ dLogits
        self._Wout -= lr * np.outer(dLogits, hs[-1])
        self._bout -= lr * dLogits
        for i in range(self.numLayers - 1, -1, -1):
            dPre = dh * (hs[i] > 0.0)
            dh = self._W[i].T @ dPre
            hPrev = x if i == 0 else hs[i - 1]
            self._W[i] -= lr * np.outer(dPre, hPrev)
            self._b[i] -= lr * dPre
        return loss

    def getHiddenActivations(self, xBatch: np.ndarray) -> list[np.ndarray]:
        """Post-ReLU hidden activations [B, width] for each hidden layer."""
        h = np.atleast_2d(np.asarray(xBatch, dtype=np.float64))
        hs: list[np.ndarray] = []
        for W, b in zip(self._W, self._b):
            h = np.maximum(h @ W.T + b, 0.0)
            hs.append(h)
        return hs
