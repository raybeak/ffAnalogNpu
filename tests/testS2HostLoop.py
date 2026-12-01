"""Unit S2.3 verification tests for Behavior Tree & isolated Two-Timescale Host Runtime."""

from __future__ import annotations

import multiprocessing as mp
import time

import numpy as np

from ffAnalogNpu.core.models import FfModelS1
from ffAnalogNpu.runtime.hostLoop import BtStatus, HostRuntime
from ffAnalogNpu.runtime.transport import LoopbackUnoQTransport
from ffAnalogNpu.sim.analogMac import AnalogMacConfig, UnipolarMosfetCrossbar4x4


def test_host_runtime_fast_tick_p99_and_failsafe_and_clean_exit() -> None:
    model = FfModelS1(width=16, numLayers=2, numClasses=4, useCropSkip=True, seed=42)
    xbar = UnipolarMosfetCrossbar4x4(AnalogMacConfig(adcBits=12), seed=42)
    xbar.programWeights(np.eye(4) * 0.5)
    tp = LoopbackUnoQTransport(xbar, timeoutMs=50.0, maxRetries=1)
    rng = np.random.default_rng(42)

    latenciesMs: list[float] = []
    with HostRuntime(model, tp, minMargin=0.0, slowDelaySec=0.20) as rt:
        for _ in range(300):
            x = rng.normal(0.0, 1.0, size=(16,))
            t0 = time.perf_counter()
            status, pred = rt.fastTick(x)
            latenciesMs.append((time.perf_counter() - t0) * 1000.0)
            assert status in (BtStatus.SUCCESS, BtStatus.FAILURE)
            assert 0 <= pred < 4

        p99 = float(np.percentile(latenciesMs, 99))
        assert p99 < 20.0

        # Inject dead link -> 2 consecutive faults must trip SAFE_FALLBACK
        tp.simulateDeadLink = True
        rt.fastTick(rng.normal(0.0, 1.0, size=(16,)))
        statusFail, _ = rt.fastTick(rng.normal(0.0, 1.0, size=(16,)))
        assert statusFail == BtStatus.SAFE_FALLBACK
        assert rt.watchdogTripped

    # Confirm zero lingering child processes after context exit
    assert len(mp.active_children()) == 0
