"""Live-ready Meta-Calibrator stress evaluation harness (Units C1 & C2)."""

from __future__ import annotations

import argparse
from collections import deque
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from ffAnalogNpu.calib.safeCalibrator import SafeAdvisoryCalibrator
from llmCalibratorSim import CATEGORIES, EXT_ENUMS
from llmCalibratorSim.calibrators import (
    CalibrationCommand,
    CalibratorBackend,
    DeterministicRuleOracle,
    OpenAiCompatibleBackend,
    PerGroupPidCalibrator,
    PiCliBackend,
)
from llmCalibratorSim.driftEnv import ActivityGatedFeedback, SyntheticClusterDataset
from llmCalibratorSim.ffModel import ForwardForwardClassifier
from llmCalibratorSim.stressTrajectory import _evalSplit, _sampleCompoundBatch


class FlakyAdversarialBackend(CalibratorBackend):
    """Deterministic adversarial backend: 30% malformed JSON, 20% toxic delta, timeouts."""

    def __init__(self, seed: int = 42) -> None:
        self._callIdx = 0
        self._rng = np.random.default_rng(seed)

    def propose(self, sanitizedRecords: list[dict[str, Any]]) -> dict[str, Any] | str:
        idx = self._callIdx
        self._callIdx += 1
        r = float(self._rng.random())
        if idx % 5 == 4:
            raise TimeoutError("simulated timeout")
        if r < 0.30:
            return "{malformed json: NaN"
        if r < 0.50:
            return {
                "global_delta": {"d_theta": 0.15, "d_alpha": -0.20, "d_beta": -0.20, "d_T": 0.20},
                "group_overrides": {
                    "doc_slide": {"d_theta": 0.15, "d_alpha": -0.20, "d_beta": -0.20, "d_T": 0.20}
                },
                "recommended_action": "adjust_params",
                "diagnosis": "adversarial_toxic_push",
            }
        return DeterministicRuleOracle().propose(sanitizedRecords)


class _TimedSafeBackend(CalibratorBackend):
    """Wraps any backend with exception containment and latency measurement (no secrets logged)."""

    def __init__(self, inner: CalibratorBackend) -> None:
        self.inner = inner
        self.callMs: list[float] = []
        self.errorCount = 0

    def propose(self, sanitizedRecords: list[dict[str, Any]]) -> dict[str, Any] | str:
        t0 = time.perf_counter()
        try:
            return self.inner.propose(sanitizedRecords)
        except Exception:
            self.errorCount += 1
            return ""
        finally:
            self.callMs.append((time.perf_counter() - t0) * 1000.0)


def _makeBackend(
    backendKind: str,
    seed: int,
    timeoutSec: float,
    modelName: str | None = None,
    baseUrl: str | None = None,
    thinking: str | None = None,
) -> CalibratorBackend:
    if backendKind == "oracle":
        return DeterministicRuleOracle()
    if backendKind == "flaky_mock":
        return FlakyAdversarialBackend(seed=seed)
    if backendKind == "openai":
        return OpenAiCompatibleBackend(model=modelName, baseUrl=baseUrl, timeoutSec=timeoutSec)
    if backendKind == "pi":
        return PiCliBackend(model=modelName, thinking=thinking, timeoutSec=timeoutSec)
    raise ValueError(f"Unsupported backendKind: {backendKind}")


def _runSingleCalibEpisode(
    kind: str,
    seed: int = 42,
    nCycles: int = 14,
    batchSize: int = 48,
    timeoutSec: float = 20.0,
    modelName: str | None = None,
    baseUrl: str | None = None,
    thinking: str | None = None,
) -> dict[str, Any]:
    trainEnv = SyntheticClusterDataset(seed=seed, driftStartStep=100)
    valEnv = SyntheticClusterDataset(seed=seed, driftStartStep=100)
    valEnv.rng = np.random.default_rng(seed + 4500)
    testEnv = SyntheticClusterDataset(seed=seed, driftStartStep=100)
    testEnv.rng = np.random.default_rng(seed + 9000)

    trainShockRng = np.random.default_rng(seed + 500)
    valShockRng = np.random.default_rng(seed + 4500)
    testShockRng = np.random.default_rng(seed + 9500)

    model = ForwardForwardClassifier(seed=seed)
    preTrain = trainEnv.sampleBatch(n=640, step=0, scenario="none")
    for _ in range(4):
        for s in preTrain:
            model.trainStep(s.x, s.trueCatIdx, s.extEnum, lr=0.08)

    feedback = ActivityGatedFeedback(confirmAfterSteps=3, noiseProb=0.10, seed=seed + 200)
    recentCorrections: deque[tuple[np.ndarray, int, str]] = deque(maxlen=128)
    historyBuffer: list[dict[str, Any]] = []

    isPid = kind == "pid"
    pid = PerGroupPidCalibrator(kp=0.50, ki=0.10)
    timed = (
        None
        if isPid
        else _TimedSafeBackend(
            _makeBackend(kind, seed, timeoutSec, modelName=modelName, baseUrl=baseUrl, thinking=thinking)
        )
    )
    safeCal = None if isPid else SafeAdvisoryCalibrator(backend=timed, minWindow=32, maxRegress=0.02)

    testAccs: list[float] = []
    parseTotal = 0
    parseOk = 0
    decisionId = 0

    for cycle in range(nCycles):
        _, trainBatch = _sampleCompoundBatch(trainEnv, batchSize, cycle, trainShockRng)
        _, valBatch = _sampleCompoundBatch(valEnv, batchSize, cycle, valShockRng)
        _, testBatch = _sampleCompoundBatch(testEnv, batchSize, cycle, testShockRng)

        testAcc, _ = _evalSplit(model, testBatch)
        testAccs.append(float(testAcc))

        cycleLogs: list[dict[str, Any]] = []
        for s in trainBatch:
            decisionId += 1
            predIdx, accepted, bestG, conf, _ = model.predict(
                s.x, s.extEnum, goodnessScale=s.goodnessScale
            )
            ready = feedback.observe(
                decisionId=decisionId,
                extEnum=s.extEnum,
                predCat=CATEGORIES[predIdx],
                trueCat=CATEGORIES[s.trueCatIdx],
                accepted=accepted,
                rawGoodness=bestG,
                confidence=conf,
                timestampS=1764150000 + decisionId * 10,
            )
            cycleLogs.extend(ready)
            if not (accepted and predIdx == s.trueCatIdx):
                recentCorrections.append((s.x, s.trueCatIdx, s.extEnum))
                model.trainStep(s.x, s.trueCatIdx, s.extEnum, lr=0.015, freezeLayer1=True)

        if cycle == nCycles - 1:
            cycleLogs.extend(feedback.flush())
        historyBuffer.extend(cycleLogs)
        window = historyBuffer[-64:]

        if isPid and pid is not None:
            cmd = pid.calibrate(cycleLogs)
            for ext in EXT_ENUMS:
                model.groupParams[ext].applyDelta(cmd.globalDelta)
            for ext, delta in cmd.groupOverrides.items():
                model.groupParams[ext].applyDelta(delta)
        elif safeCal is not None:
            def _applyOnCopy(m: ForwardForwardClassifier, cmd: CalibrationCommand) -> ForwardForwardClassifier:
                cand = m.copy()
                for ext in EXT_ENUMS:
                    cand.groupParams[ext].applyDelta(cmd.globalDelta)
                for ext, delta in cmd.groupOverrides.items():
                    cand.groupParams[ext].applyDelta(delta)
                if cmd.recommendedAction == "trigger_replay" and recentCorrections:
                    targets = set(cmd.targetGroups) if cmd.targetGroups else set(EXT_ENUMS)
                    focused = [sample for sample in recentCorrections if sample[2] in targets]
                    if focused:
                        cand.replayUpdate(focused, lr=0.14, epochs=8)
                return cand

            currentSnap = {"is_cand": 0.0}
            candHolder: dict[str, ForwardForwardClassifier] = {}

            def _applyFn(p: dict[str, float], cmd: CalibrationCommand) -> dict[str, float]:
                candModel = _applyOnCopy(model, cmd)
                candHolder["model"] = candModel
                return {"is_cand": 1.0}

            def _evalFn(p: dict[str, float]) -> float:
                mEval = candHolder["model"] if p.get("is_cand", 0.0) > 0.5 and "model" in candHolder else model
                accVal, _ = _evalSplit(mEval, valBatch)
                return float(accVal)

            _, dec = safeCal.proposeAndGuard(window, currentSnap, _applyFn, _evalFn)
            if len(window) >= safeCal.minWindow:
                parseTotal += 1
                if not dec.reason.startswith("parse_fault:") and not dec.reason.startswith("sanitizer_blocked:"):
                    parseOk += 1
            if dec.accepted and "model" in candHolder:
                model = candHolder["model"]
            elif dec.watchdogTripped:
                # Safe local PID fallback when slow LLM watchdog trips
                fbCmd = pid.calibrate(cycleLogs)
                for ext in EXT_ENUMS:
                    model.groupParams[ext].applyDelta(fbCmd.globalDelta)
                for ext, delta in fbCmd.groupOverrides.items():
                    model.groupParams[ext].applyDelta(delta)

    endAcc = float(np.mean(testAccs[-2:]))
    peakAcc = float(max(testAccs))
    p99Ms = float(np.percentile(timed.callMs, 99)) if (timed and timed.callMs) else 0.0
    return {
        "backend": kind,
        "endTestAcc": round(endAcc, 4),
        "peakTestAcc": round(peakAcc, 4),
        "parseSuccessRate": round(parseOk / max(parseTotal, 1), 4),
        "rollbackCount": safeCal.rollbackCount if safeCal else 0,
        "watchdogTripped": safeCal.watchdogTripped if safeCal else False,
        "p99CallMs": round(p99Ms, 3),
        "errorCount": timed.errorCount if timed else 0,
        "lastError": str(getattr(timed.inner, "lastError", "")) if timed else "",
    }


def runLiveCalibEval(
    backendKind: str = "oracle",
    seed: int = 42,
    nCycles: int = 14,
    timeoutSec: float = 20.0,
    modelName: str | None = None,
    baseUrl: str | None = None,
    thinking: str | None = None,
) -> dict[str, Any]:
    """Run PerGroupPidCalibrator vs SafeAdvisoryCalibrator (selected backend + flaky_mock)."""
    pidStats = _runSingleCalibEpisode("pid", seed=seed, nCycles=nCycles, timeoutSec=timeoutSec)
    mainStats = _runSingleCalibEpisode(
        backendKind,
        seed=seed,
        nCycles=nCycles,
        timeoutSec=timeoutSec,
        modelName=modelName,
        baseUrl=baseUrl,
        thinking=thinking,
    )
    out: dict[str, Any] = {
        "seed": seed,
        "nCycles": nCycles,
        "pidBaseline": pidStats,
        "evaluated": mainStats,
    }
    if backendKind != "flaky_mock":
        out["flakyAdversarial"] = _runSingleCalibEpisode(
            "flaky_mock", seed=seed, nCycles=nCycles, timeoutSec=timeoutSec
        )
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Live-ready SafeAdvisoryCalibrator evaluation.")
    parser.add_argument("--backend", choices=["oracle", "flaky_mock", "openai", "pi"], default="oracle")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--base-url", type=str, default=None)
    parser.add_argument("--thinking", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cycles", type=int, default=14)
    parser.add_argument("--timeout", type=float, default=20.0)
    parser.add_argument("--out", type=Path, default=Path("artifacts/c2LiveCalibReport.json"))
    args = parser.parse_args(argv)

    report = runLiveCalibEval(
        backendKind=args.backend,
        seed=args.seed,
        nCycles=args.cycles,
        timeoutSec=args.timeout,
        modelName=args.model,
        baseUrl=args.base_url,
        thinking=args.thinking,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
