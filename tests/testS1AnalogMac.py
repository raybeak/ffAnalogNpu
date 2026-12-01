"""Unit S1.1 verification tests for 4x4 Unipolar MOSFET Physics Twin (Neon TDD gate)."""

from __future__ import annotations

import numpy as np
import pytest

from ffAnalogNpu.sim.analogMac import AnalogMacConfig, UnipolarMosfetCrossbar4x4
from ffAnalogNpu.types import MacBackendProtocol


def test_unipolar_enforcement_rejects_negative_delta_vin() -> None:
    xbar = UnipolarMosfetCrossbar4x4(AnalogMacConfig(adcBits=12), seed=42)
    xbar.programWeights(np.zeros((4, 4), dtype=np.float64))
    with pytest.raises(ValueError):
        xbar.readTiaAdc(np.array([-0.01, 0.02, 0.0, 0.05]))


def test_ideal_12bit_mac_matches_numpy_within_3pct() -> None:
    cfg = AnalogMacConfig(
        sigmaVthFrac=0.0,
        qInj=0.0,
        vOsStd=0.0,
        thermalNoiseStd=0.0,
        adcBits=12,
    )
    xbar = UnipolarMosfetCrossbar4x4(cfg, seed=42)
    assert isinstance(xbar, MacBackendProtocol)

    rng = np.random.default_rng(42)
    w = rng.uniform(-0.8, 0.8, size=(4, 4))
    xbar.programWeights(w)

    errs = []
    for _ in range(20):
        x = rng.uniform(-1.0, 1.0, size=(4,))
        yIdeal = w @ x
        yAnalog = xbar.matmul4x4(x)
        rms = float(np.sqrt(np.mean((yAnalog - yIdeal) ** 2)))
        ref = float(np.sqrt(np.mean(yIdeal ** 2))) + 1e-8
        errs.append(rms / ref)

    assert float(np.mean(errs)) < 0.03


def test_droop_and_vth_mismatch_degrade_uncalibrated_mac() -> None:
    rng = np.random.default_rng(7)
    w = rng.uniform(-0.8, 0.8, size=(4, 4))
    x = np.array([0.8, 0.4, 0.6, 0.2])
    yIdeal = w @ x

    clean = UnipolarMosfetCrossbar4x4(
        AnalogMacConfig(sigmaVthFrac=0.0, qInj=0.0, vOsStd=0.0, thermalNoiseStd=0.0, adcBits=12),
        seed=7,
    )
    clean.programWeights(w)
    errClean = float(np.linalg.norm(clean.matmul4x4(x) - yIdeal))

    noisy = UnipolarMosfetCrossbar4x4(
        AnalogMacConfig(sigmaVthFrac=0.10, adcBits=8, rLeak=5e6, cGate=100e-9),
        seed=7,
    )
    noisy.programWeights(w)
    noisy.applyDroop(dtSec=0.2)
    errNoisy = float(np.linalg.norm(noisy.matmul4x4(x) - yIdeal))
    assert errNoisy > errClean * 2.0


def test_tiled_16x16_matmul_matches_and_tracks_reloads() -> None:
    cfg = AnalogMacConfig(sigmaVthFrac=0.0, qInj=0.0, vOsStd=0.0, thermalNoiseStd=0.0, adcBits=12)
    xbar = UnipolarMosfetCrossbar4x4(cfg, seed=42)
    rng = np.random.default_rng(11)
    w16 = rng.uniform(-0.5, 0.5, size=(16, 16))
    x16 = rng.uniform(0.0, 1.0, size=(16,))

    yAnalog, stats = xbar.matmulTiled(x16, w16)
    yIdeal = w16 @ x16
    relErr = float(np.linalg.norm(yAnalog - yIdeal) / (np.linalg.norm(yIdeal) + 1e-8))
    assert yAnalog.shape == (16,)
    assert relErr < 0.04
    assert stats["tileReloads"] == 16
    assert stats["latencyUs"] > 0.0
