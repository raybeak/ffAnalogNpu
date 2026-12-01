"""Behavior Tree condition hook & process-isolated Two-Timescale Host Runtime (Unit S2.3)."""

from __future__ import annotations

import enum
import multiprocessing as mp
import os
import queue
import time
from typing import Any

import numpy as np

from ffAnalogNpu.core.models import FfModelS1
from ffAnalogNpu.runtime.chunkStreamer import RingBufferActivationStreamer
from ffAnalogNpu.runtime.transport import LoopbackUnoQTransport, TransportTimeoutError


class BtStatus(enum.Enum):
    """Robotics Behavior Tree condition node status."""

    SUCCESS = "SUCCESS"
    FAILURE = "FAILURE"
    SAFE_FALLBACK = "SAFE_FALLBACK"


class FfBehaviorTreeCondition:
    """Maps single-pass FF goodness margin into a deterministic BT status."""

    def __init__(self, minMargin: float = 0.05) -> None:
        self.minMargin = minMargin

    def evaluate(self, margin: float, watchdogTripped: bool = False) -> BtStatus:
        if watchdogTripped:
            return BtStatus.SAFE_FALLBACK
        return BtStatus.SUCCESS if margin >= self.minMargin else BtStatus.FAILURE


def _slowCalibratorWorker(
    inQ: mp.Queue[Any],
    outQ: mp.Queue[Any],
    stopEvt: Any,
    simulatedDelaySec: float,
) -> None:
    try:
        os.nice(19)
    except OSError:
        pass
    while not stopEvt.is_set():
        try:
            batch = inQ.get(timeout=0.05)
        except queue.Empty:
            continue
        if batch is None:
            break
        if simulatedDelaySec > 0.0:
            time.sleep(simulatedDelaySec)
        # Advisory-only clamped recommendation (never touches hardware directly)
        try:
            outQ.put_nowait({"recommended_action": "noop", "batch_len": len(batch)})
        except queue.Full:
            pass


class HostRuntime:
    """Context-managed host loop isolating slow LLM calibration from fast BT ticks."""

    def __init__(
        self,
        model: FfModelS1,
        transport: LoopbackUnoQTransport,
        minMargin: float = 0.02,
        slowDelaySec: float = 0.0,
    ) -> None:
        self.model = model
        self.transport = transport
        self.streamer = RingBufferActivationStreamer(capacityChunks=128, chunkWidth=4)
        self.bt = FfBehaviorTreeCondition(minMargin=minMargin)
        self._slowDelaySec = slowDelaySec
        self._ctx = mp.get_context("spawn")
        self._inQ: mp.Queue[Any] = self._ctx.Queue(maxsize=4)
        self._outQ: mp.Queue[Any] = self._ctx.Queue(maxsize=4)
        self._stopEvt = self._ctx.Event()
        self._proc: mp.Process | None = None
        self.consecutiveLinkFaults = 0
        self.watchdogTripped = False
        self.advisoriesReceived = 0

    def __enter__(self) -> HostRuntime:
        self._proc = self._ctx.Process(
            target=_slowCalibratorWorker,
            args=(self._inQ, self._outQ, self._stopEvt, self._slowDelaySec),
            daemon=True,
        )
        self._proc.start()
        return self

    def __exit__(self, excType: Any, excVal: Any, excTb: Any) -> None:
        self._stopEvt.set()
        try:
            self._inQ.put_nowait(None)
        except queue.Full:
            pass
        if self._proc is not None:
            self._proc.join(timeout=1.0)
            if self._proc.is_alive():
                self._proc.terminate()
                self._proc.join(timeout=0.5)
            self._proc = None

    def fastTick(self, x16: np.ndarray) -> tuple[BtStatus, int]:
        """Execute one non-blocking fast tick: Stream -> UNO Q MAC -> FF -> BT."""
        self.streamer.pushVector(x16)
        chunk = self.streamer.popChunk()
        assert chunk is not None
        try:
            _ = self.transport.executeMac4x4(chunk)
            self.consecutiveLinkFaults = 0
        except (TransportTimeoutError, ValueError):
            self.consecutiveLinkFaults += 1
            if self.consecutiveLinkFaults >= 2:
                self.watchdogTripped = True
            return self.bt.evaluate(0.0, watchdogTripped=self.watchdogTripped), -1

        res = self.model.predict(x16)
        # Non-blocking telemetry push & advisory poll (never stalls BT tick)
        try:
            self._inQ.put_nowait([{"pred": res.predClass, "margin": res.margin}])
        except queue.Full:
            pass
        try:
            _ = self._outQ.get_nowait()
            self.advisoriesReceived += 1
        except queue.Empty:
            pass
        return self.bt.evaluate(res.margin, watchdogTripped=self.watchdogTripped), res.predClass
