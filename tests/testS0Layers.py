"""Unit S0.1 verification tests for core FF primitives (Neon TDD gate)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from ffAnalogNpu.core.layers import (
    FixedCropSkip,
    classGroupGoodness,
    depthLogScale,
    effectiveRank,
    l2Normalize,
)


def test_l2_normalize_is_non_centered_and_unit_norm() -> None:
    x = np.array([[3.0, 4.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]])
    xh = l2Normalize(x)
    assert xh.shape == x.shape
    norms = np.linalg.norm(xh, axis=-1)
    assert np.allclose(norms, 1.0, atol=1e-6)
    # Must NOT be mean-centered (all-positive input stays positive)
    assert np.all(xh[1] > 0.4)


def test_class_group_goodness_nonzero_std_and_values() -> None:
    # 16 neurons -> 4 groups of 4
    h = np.array(
        [
            [1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 0.0, 0.0, 0.0, 0.0, 3.0, 3.0, 3.0, 3.0],
            [0.5, 0.5, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 2.0, 2.0, 2.0, 2.0, 1.0, 1.0, 1.0, 1.0],
        ]
    )
    g = classGroupGoodness(h, numClasses=4)
    assert g.shape == (2, 4)
    assert np.allclose(g[0], [1.0, 4.0, 0.0, 9.0])
    assert float(g.std()) > 0.0

    # Also support 1D single sample [16] -> [4]
    g1 = classGroupGoodness(h[0], numClasses=4)
    assert g1.shape == (4,)
    assert np.allclose(g1, [1.0, 4.0, 0.0, 9.0])


def test_fixed_crop_skip_deterministic_and_shapes() -> None:
    skipOn = FixedCropSkip(width=16, rawCropDim=2, prevCropDim=2, seed=42, enabled=True)
    skipOff = FixedCropSkip(width=16, rawCropDim=2, prevCropDim=2, seed=42, enabled=False)

    xRaw = np.arange(16, dtype=np.float64)
    hPrev = np.arange(100, 116, dtype=np.float64)
    hComp12 = np.ones(12, dtype=np.float64) * 7.0
    hComp16 = np.ones(16, dtype=np.float64) * 7.0

    outOn = skipOn.combine(xRaw, hPrev, hComp12)
    assert outOn.shape == (16,)
    assert skipOn.computeDim == 12
    assert np.allclose(outOn[4:], 7.0)

    outOff = skipOff.combine(xRaw, hPrev, hComp16)
    assert outOff.shape == (16,)
    assert skipOff.computeDim == 16
    assert np.allclose(outOff, 7.0)

    # Batch support [B, 16]
    outBatch = skipOn.combine(
        np.tile(xRaw, (3, 1)),
        np.tile(hPrev, (3, 1)),
        np.tile(hComp12, (3, 1)),
    )
    assert outBatch.shape == (3, 16)


def test_depth_log_scale_1_indexed() -> None:
    with pytest.raises(ValueError):
        depthLogScale(0, 4)
    with pytest.raises(ValueError):
        depthLogScale(5, 4)

    s1 = depthLogScale(1, 4)
    s4 = depthLogScale(4, 4)
    assert s1 == pytest.approx(math.log(2.0) / math.log(5.0))
    assert s1 > 0.0
    assert s4 == pytest.approx(1.0)
    assert depthLogScale(1, 4) < depthLogScale(2, 4) < depthLogScale(3, 4) < depthLogScale(4, 4)


def test_effective_rank_identity_vs_rank1() -> None:
    ident = np.eye(16, dtype=np.float64)
    assert effectiveRank(ident) == pytest.approx(16.0, rel=1e-3)

    rank1 = np.ones((32, 16), dtype=np.float64)
    assert effectiveRank(rank1) == pytest.approx(1.0, rel=1e-3)
