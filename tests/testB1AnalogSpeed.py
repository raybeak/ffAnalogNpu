"""Unit B1 verification tests for vectorized fast analog tile twin."""

from __future__ import annotations

import time

import numpy as np

from ffAnalogNpu.sim.analogMac import AnalogMacConfig, UnipolarMosfetCrossbar4x4


def test_matmul_tiled_fast_zero_noise_parity_with_scalar() -> None:
    cfg = AnalogMacConfig(
        sigmaVthFrac=0.0,
        qInj=0.0,
        vOsStd=0.0,
        thermalNoiseStd=0.0,
        adcBits=12,
    )
    xbarScalar = UnipolarMosfetCrossbar4x4(cfg, seed=42)
    xbarFast = UnipolarMosfetCrossbar4x4(cfg, seed=42)
    rng = np.random.default_rng(42)

    for shape in ((16, 16), (12, 16), (4, 16)):
        w = rng.uniform(-0.8, 0.8, size=shape)
        for _ in range(10):
            x = rng.uniform(-1.0, 1.0, size=(shape[1],))
            yScalar, statsScalar = xbarScalar.matmulTiled(x, w)
            yFast, statsFast = xbarFast.matmulTiledFast(x, w)
            assert statsFast == statsScalar
            assert float(np.max(np.abs(yFast - yScalar))) < 1e-9


def test_matmul_tiled_fast_speedup_and_batched_parity() -> None:
    cfg = AnalogMacConfig(
        sigmaVthFrac=0.0,
        qInj=0.0,
        vOsStd=0.0,
        thermalNoiseStd=0.0,
        adcBits=10,
    )
    xbar = UnipolarMosfetCrossbar4x4(cfg, seed=7)
    rng = np.random.default_rng(7)
    w = rng.uniform(-0.6, 0.6, size=(16, 16))
    xs = rng.uniform(-1.0, 1.0, size=(100, 16))

    t0 = time.perf_counter()
    ysScalar = np.stack([xbar.matmulTiled(x, w)[0] for x in xs], axis=0)
    scalarTime = time.perf_counter() - t0

    t1 = time.perf_counter()
    ysFast = np.stack([xbar.matmulTiledFast(x, w)[0] for x in xs], axis=0)
    fastTime = time.perf_counter() - t1

    assert float(np.max(np.abs(ysFast - ysScalar))) < 1e-9
    assert scalarTime / max(fastTime, 1e-9) >= 3.0

    # Also verify batched matrix helper matches single-vector matmulTiledFast
    ysBatch, _ = xbar.matmulMatrixFast(xs, w)
    assert float(np.max(np.abs(ysBatch - ysFast))) < 1e-9
