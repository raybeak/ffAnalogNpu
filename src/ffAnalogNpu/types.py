"""Canonical types, frozen constants, and narrow protocols for ffAnalogNpu (Unit S0.0)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np


@dataclass(frozen=True)
class CanonicalConfig:
    """Single source of truth for Stage S0-S2 software and co-sim constants."""

    logicalWidth: int = 16
    numClasses: int = 4
    featureDim: int = 32
    seeds: tuple[int, ...] = (42, 101, 202)
    extEnums: tuple[str, ...] = ("doc_slide", "doc_hwpx", "doc_md", "media_img")
    outcomes: tuple[str, ...] = ("TP", "FP", "FN")
    vddAnalog: float = 5.0
    vRef: float = 2.048
    maxDeltaVin: float = 0.100
    vGateMin: float = 2.8
    vGateMax: float = 5.0


@dataclass(frozen=True)
class LayerTelemetry:
    """Per-layer forward/update diagnostics."""

    layerIdx: int
    meanGoodness: float
    goodnessStd: float
    effectiveRank: float
    dopamineScale: float


@dataclass(frozen=True)
class StepResult:
    """Single-step prediction and confidence output."""

    predClass: int
    classGoodness: np.ndarray
    margin: float
    confidence: float


@runtime_checkable
class ClassifierProtocol(Protocol):
    """Atomic swappable classifier interface shared by BP, S1, S2, and S3."""

    def predict(self, x: np.ndarray) -> StepResult:
        """Run single-pass inference on a single sample vector x."""
        ...

    def trainStep(
        self,
        x: np.ndarray,
        trueClass: int,
        lr: float = 0.05,
        rewardScore: float | None = None,
    ) -> float:
        """Perform one local or BP training step and return scalar loss/metric."""
        ...

    def getHiddenActivations(self, xBatch: np.ndarray) -> list[np.ndarray]:
        """Return list of hidden activation matrices [B, D] per layer for rank audit."""
        ...


@runtime_checkable
class MacBackendProtocol(Protocol):
    """Swappable 4x4 MAC backend interface (ideal digital vs. MOSFET physics twin)."""

    def matmul4x4(self, xRow4: np.ndarray, wTile4x4: np.ndarray) -> np.ndarray:
        """Compute 4-element vector x 4x4 tile MAC."""
        ...
