"""Unit S0.0 verification tests for canonical types and protocols."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from ffAnalogNpu.types import (
    CanonicalConfig,
    ClassifierProtocol,
    LayerTelemetry,
    MacBackendProtocol,
    StepResult,
)
from llmCalibratorSim import CATEGORIES, EXT_ENUMS, FEATURE_DIM, OUTCOMES


def test_canonical_config_matches_copied_baseline() -> None:
    cfg = CanonicalConfig()
    assert cfg.logicalWidth == 16
    assert cfg.numClasses == len(CATEGORIES) == 4
    assert cfg.featureDim == FEATURE_DIM == 32
    assert cfg.extEnums == EXT_ENUMS
    assert cfg.outcomes == OUTCOMES
    assert cfg.seeds == (42, 101, 202)
    assert cfg.vRef == pytest.approx(2.048)
    assert cfg.vGateMin < cfg.vGateMax <= cfg.vddAnalog


def test_canonical_config_is_frozen() -> None:
    cfg = CanonicalConfig()
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.logicalWidth = 8  # type: ignore[misc]


def test_protocols_and_telemetry_dataclasses() -> None:
    tel = LayerTelemetry(
        layerIdx=1,
        meanGoodness=0.5,
        goodnessStd=0.1,
        effectiveRank=12.0,
        dopamineScale=0.63,
    )
    res = StepResult(
        predClass=1,
        classGoodness=np.array([0.1, 0.8, 0.2, 0.1]),
        margin=0.6,
        confidence=0.75,
    )
    assert tel.layerIdx == 1
    assert res.predClass == 1
    assert hasattr(ClassifierProtocol, "predict")
    assert hasattr(ClassifierProtocol, "trainStep")
    assert hasattr(MacBackendProtocol, "matmul4x4")
