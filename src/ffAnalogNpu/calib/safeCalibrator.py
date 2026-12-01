"""1-Hot 4-Pulse Per-Cell PI Trim & Safe Advisory LLM Calibrator (Unit S1.2)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from ffAnalogNpu.sim.analogMac import UnipolarMosfetCrossbar4x4
from llmCalibratorSim.calibrators import (
    CalibrationCommand,
    CalibratorBackend,
    ClampedLlmCalibrator,
)
from llmCalibratorSim.sanitizer import SovereigntyViolationError, sanitizeTelemetryArray


class OneHotPerCellPiTrim:
    """Non-destructive 4-pulse 1-hot calibration observing all 16 cells via TIA/ADC only."""

    def __init__(
        self,
        calPulseV: float = 0.050,
        kp: float = 0.65,
        ki: float = 0.25,
        trimLimitV: float = 0.80,
    ) -> None:
        self.calPulseV = calPulseV
        self.kp = kp
        self.ki = ki
        self.trimLimitV = trimLimitV
        self.vTrim = np.zeros((4, 4), dtype=np.float64)
        self._integral = np.zeros((4, 4), dtype=np.float64)

    def calibrateStep(self, xbar: UnipolarMosfetCrossbar4x4, wTile4x4: np.ndarray) -> float:
        """Measure all 16 cells with 4 1-hot pulses (zero direct gate read) and update PI LUT."""
        c = xbar.cfg
        w = np.asarray(wTile4x4, dtype=np.float64)
        wMaxAbs = max(float(np.max(np.abs(w))), 1e-6)
        vTargetGate = np.clip(
            xbar.vGateMid + (w / wMaxAbs) * xbar.halfSpan, c.vGateMin, c.vGateMax
        )
        vOvTarget = np.maximum(vTargetGate - c.vRef - c.vThNominal, 0.0)
        iTarget = c.betaMos * np.maximum(
            vOvTarget * self.calPulseV - 0.5 * (self.calPulseV ** 2), 0.0
        )

        # Observe all 16 cells via 4 sequential 1-hot row pulses on TIA/ADC
        iMeas = np.zeros((4, 4), dtype=np.float64)
        for rowIdx in range(4):
            dVin = np.zeros(4, dtype=np.float64)
            dVin[rowIdx] = self.calPulseV
            vOut = xbar.readTiaAdc(dVin)
            iMeas[:, rowIdx] = np.maximum((c.vRef - vOut) / c.rFeedback, 0.0)

        errV = (iTarget - iMeas) / (c.betaMos * self.calPulseV + 1e-12)
        self._integral = np.clip(self._integral + errV, -self.trimLimitV, self.trimLimitV)
        self.vTrim = np.clip(self.kp * errV + self.ki * self._integral, -self.trimLimitV, self.trimLimitV)
        xbar.vTrim = self.vTrim.copy()
        xbar.programWeights(w, vTrim=self.vTrim)
        return float(np.sqrt(np.mean(errV ** 2)))


@dataclass
class AdvisoryDecision:
    """Outcome of a guarded LLM calibration proposal."""

    accepted: bool
    rolledBack: bool
    watchdogTripped: bool
    reason: str
    command: CalibrationCommand


class SafeAdvisoryCalibrator:
    """Wraps ClampedLlmCalibrator with min-window, Accept-Test, Rollback, and Watchdog."""

    def __init__(
        self,
        backend: CalibratorBackend | None = None,
        minWindow: int = 32,
        maxRegress: float = 0.01,
        maxConsecutiveFaults: int = 2,
    ) -> None:
        self._inner = ClampedLlmCalibrator(backend=backend)
        self.minWindow = minWindow
        self.maxRegress = maxRegress
        self.maxConsecutiveFaults = maxConsecutiveFaults
        self.consecutiveFaults = 0
        self.rollbackCount = 0
        self.watchdogTripped = False

    def proposeAndGuard(
        self,
        records: list[dict[str, Any]],
        currentParams: dict[str, float],
        applyFn: Callable[[dict[str, float], CalibrationCommand], dict[str, float]],
        evalFn: Callable[[dict[str, float]], float],
    ) -> tuple[dict[str, float], AdvisoryDecision]:
        """Sanitize, clamp, accept-test, and rollback on any regression or fault."""
        lastGood = dict(currentParams)
        if len(records) < self.minWindow:
            return lastGood, AdvisoryDecision(
                False, False, self.watchdogTripped, "window_too_small", CalibrationCommand()
            )

        try:
            sanitized = sanitizeTelemetryArray(records)
            cmd = self._inner.calibrate(sanitized)
        except SovereigntyViolationError as exc:
            self.consecutiveFaults += 1
            self.watchdogTripped = self.consecutiveFaults >= self.maxConsecutiveFaults
            return lastGood, AdvisoryDecision(
                False, False, self.watchdogTripped, f"sanitizer_blocked:{exc}", CalibrationCommand()
            )

        if not self._inner.lastParseOk:
            self.consecutiveFaults += 1
            self.watchdogTripped = self.consecutiveFaults >= self.maxConsecutiveFaults
            return lastGood, AdvisoryDecision(
                False, False, self.watchdogTripped, f"parse_fault:{cmd.diagnosis}", cmd
            )

        if cmd.recommendedAction == "noop":
            self.consecutiveFaults = 0
            return lastGood, AdvisoryDecision(False, False, False, "noop", cmd)

        baseScore = float(evalFn(lastGood))
        candidate = applyFn(dict(lastGood), cmd)
        candScore = float(evalFn(candidate))

        if candScore + self.maxRegress < baseScore:
            self.rollbackCount += 1
            self.consecutiveFaults += 1
            self.watchdogTripped = self.consecutiveFaults >= self.maxConsecutiveFaults
            return lastGood, AdvisoryDecision(
                False, True, self.watchdogTripped, "accept_test_rollback", cmd
            )

        self.consecutiveFaults = 0
        self.watchdogTripped = False
        return candidate, AdvisoryDecision(True, False, False, "accepted", cmd)
