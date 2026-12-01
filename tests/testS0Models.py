"""Unit S0.2 verification tests for BP, S1, S2, and S3 models (Neon TDD gate)."""

from __future__ import annotations

import numpy as np
import pytest

from ffAnalogNpu.core.models import (
    BpMlpBaseline,
    FfModelS1,
    FfModelS2,
    FfModelS3,
    makeInputProjector,
)
from ffAnalogNpu.types import ClassifierProtocol, StepResult
from llmCalibratorSim.driftEnv import SyntheticClusterDataset


def _make_projected_samples(seed: int = 42, n: int = 160) -> tuple[np.ndarray, np.ndarray]:
    ds = SyntheticClusterDataset(seed=seed)
    proj = makeInputProjector(inDim=32, outDim=16, seed=seed)
    batch = ds.sampleBatch(n=n, step=0, scenario="none")
    xs = np.stack([proj @ s.x for s in batch], axis=0)
    ys = np.array([s.trueCatIdx for s in batch], dtype=np.int64)
    return xs, ys


def _eval_acc(model: ClassifierProtocol, xs: np.ndarray, ys: np.ndarray) -> float:
    correct = sum(1 for x, y in zip(xs, ys) if model.predict(x).predClass == int(y))
    return correct / len(ys)


def test_projector_is_deterministic_and_row_orthonormal() -> None:
    p1 = makeInputProjector(32, 16, seed=42)
    p2 = makeInputProjector(32, 16, seed=42)
    assert p1.shape == (16, 32)
    assert np.allclose(p1, p2)
    assert np.allclose(p1 @ p1.T, np.eye(16), atol=1e-6)


@pytest.mark.parametrize("useCropSkip", [False, True])
def test_s1_and_bp_protocol_and_learning(useCropSkip: bool) -> None:
    xs, ys = _make_projected_samples(seed=42, n=120)
    bp = BpMlpBaseline(width=16, numLayers=2, numClasses=4, seed=42)
    s1 = FfModelS1(width=16, numLayers=2, numClasses=4, alpha=2.0, useCropSkip=useCropSkip, seed=42)

    assert isinstance(bp, ClassifierProtocol)
    assert isinstance(s1, ClassifierProtocol)

    for _ in range(6):
        for x, y in zip(xs, ys):
            bp.trainStep(x, int(y), lr=0.05)
            s1.trainStep(x, int(y), lr=0.06)

    assert _eval_acc(bp, xs, ys) >= 0.75
    assert _eval_acc(s1, xs, ys) >= 0.65

    res = s1.predict(xs[0])
    assert isinstance(res, StepResult)
    assert res.classGoodness.shape == (4,)
    hiddens = s1.getHiddenActivations(xs[:16])
    assert len(hiddens) == 2
    assert all(h.shape == (16, 16) for h in hiddens)


def test_s2_non_negative_dopamine_gate_and_learning() -> None:
    xs, ys = _make_projected_samples(seed=42, n=120)
    s2 = FfModelS2(width=16, numLayers=2, numClasses=4, alpha=2.0, useCropSkip=True, seed=42)
    assert isinstance(s2, ClassifierProtocol)

    for _ in range(6):
        for x, y in zip(xs, ys):
            pred = s2.predict(x).predClass
            r = 1.0 if pred == int(y) else 0.0
            s2.trainStep(x, int(y), lr=0.08, rewardScore=r)
            assert s2.lastDopamine >= 0.0

    assert _eval_acc(s2, xs, ys) >= 0.65


def test_s3_two_point_antithetic_perturbation_learns() -> None:
    xs, ys = _make_projected_samples(seed=42, n=120)
    s3 = FfModelS3(width=16, numLayers=2, numClasses=4, sigmaXi=0.08, useCropSkip=True, seed=42)
    assert isinstance(s3, ClassifierProtocol)

    for _ in range(12):
        for x, y in zip(xs, ys):
            s3.trainStep(x, int(y), lr=0.06)
            assert -1.0 <= s3.lastDopamine <= 1.0

    # S3 is higher-variance; verify it clearly learns above random chance (0.25)
    assert _eval_acc(s3, xs, ys) >= 0.50
