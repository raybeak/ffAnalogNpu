"""Core Forward-Forward primitives: normalization, group goodness, skip fusion, depth/rank metrics."""

from __future__ import annotations

import math

import numpy as np


def l2Normalize(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """L2-normalize along the last axis; never mean-centered, so sign structure is preserved.

    Accepts 1D [D] or 2D [B, D]; returns the same shape with unit-norm last axis.
    """
    arr = np.asarray(x, dtype=np.float64)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.maximum(norms, eps)


def classGroupGoodness(h: np.ndarray, numClasses: int = 4) -> np.ndarray:
    """Per-class-group Forward-Forward goodness: mean squared activation per contiguous group.

    Splits the last axis into ``numClasses`` groups. Accepts 1D [D] (returns
    [numClasses]) or 2D [B, D] (returns [B, numClasses]).
    """
    arr = np.asarray(h, dtype=np.float64)
    squeezed = arr.ndim == 1
    if squeezed:
        arr = arr[np.newaxis, :]
    dim = arr.shape[-1]
    if dim % numClasses != 0:
        raise ValueError(f"last dim {dim} not divisible by numClasses={numClasses}")
    groups = arr.reshape(*arr.shape[:-1], numClasses, dim // numClasses)
    goodness = np.mean(np.square(groups), axis=-1)
    return goodness[0] if squeezed else goodness


class FixedCropSkip:
    """Deterministic fixed-index crop skip: prepend seeded raw/prev scalars to the compute stream.

    When enabled, fixed indices (drawn once from a seeded RNG) select
    ``rawCropDim`` scalars from xRaw and ``prevCropDim`` from hPrev; these are
    concatenated ahead of the narrower compute stream so the fused vector keeps
    the full layer width. When disabled, the compute stream must already be
    full width and is returned unchanged.
    """

    def __init__(
        self,
        width: int = 16,
        rawCropDim: int = 2,
        prevCropDim: int = 2,
        seed: int = 42,
        enabled: bool = True,
    ) -> None:
        if rawCropDim < 0 or prevCropDim < 0 or rawCropDim + prevCropDim > width:
            raise ValueError("crop dims must be non-negative and fit within width")
        self.width = width
        self.rawCropDim = rawCropDim
        self.prevCropDim = prevCropDim
        self.enabled = enabled
        rng = np.random.default_rng(seed)
        self._rawIdx = np.sort(rng.choice(width, size=rawCropDim, replace=False))
        self._prevIdx = np.sort(rng.choice(width, size=prevCropDim, replace=False))

    @property
    def computeDim(self) -> int:
        """Width of the expected compute stream (full width minus skipped scalars when enabled)."""
        if not self.enabled:
            return self.width
        return self.width - (self.rawCropDim + self.prevCropDim)

    def combine(self, xRaw: np.ndarray, hPrev: np.ndarray, hComp: np.ndarray) -> np.ndarray:
        """Fuse fixed raw/prev crops with the compute stream along the last axis (1D or batched)."""
        raw = np.asarray(xRaw, dtype=np.float64)
        prev = np.asarray(hPrev, dtype=np.float64)
        comp = np.asarray(hComp, dtype=np.float64)
        if not self.enabled:
            if comp.shape[-1] != self.width:
                raise ValueError("disabled skip requires a full-width compute stream")
            return comp
        if comp.shape[-1] != self.computeDim:
            raise ValueError(f"compute width {comp.shape[-1]} != expected {self.computeDim}")
        return np.concatenate([raw[..., self._rawIdx], prev[..., self._prevIdx], comp], axis=-1)


def depthLogScale(layerIdx1Based: int, totalLayers: int) -> float:
    """Monotone logarithmic depth scale: log(idx + 1) / log(totalLayers + 1).

    Requires 1 <= layerIdx1Based <= totalLayers; the deepest layer scales to
    exactly 1.0 while early layers receive smaller scales.
    """
    if totalLayers < 1:
        raise ValueError("totalLayers must be >= 1")
    if not 1 <= layerIdx1Based <= totalLayers:
        raise ValueError(f"layerIdx1Based must be in [1, {totalLayers}], got {layerIdx1Based}")
    return math.log(layerIdx1Based + 1.0) / math.log(totalLayers + 1.0)


def effectiveRank(H: np.ndarray, eps: float = 1e-12) -> float:
    """Entropy-based effective rank: exp(entropy of normalized singular values).

    Returns ~true rank for flat spectra (identity) and ~1 for rank-1 matrices,
    degrading smoothly for decaying spectra.
    """
    arr = np.asarray(H, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("effectiveRank expects a 2D matrix")
    sv = np.linalg.svd(arr, compute_uv=False)
    total = float(sv.sum())
    if total <= eps:
        return 0.0
    p = sv / total
    p = p[p > eps]
    entropy = -float(np.sum(p * np.log(p)))
    return float(math.exp(entropy))
