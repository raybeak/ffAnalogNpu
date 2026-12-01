"""Track 2: Analog Breaking-Point Sweep (PI Trim Ablation, ADC/Droop Cliff, Deep Analog Scaling)."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

from ffAnalogNpu.sim.analogTrain import runAnalogInLoopTrain


def runTrack2BreakingPointSweep(
    seeds: tuple[int, ...] = (42, 101, 202),
    piTrimSigmas: tuple[float, ...] = (0.10, 0.20, 0.30),
    adcList: tuple[int, ...] = (6, 8, 10),
    droopList: tuple[float, ...] = (1.0, 0.995, 0.98, 0.95),
    depthList: tuple[int, ...] = (4, 8, 16),
    cliffThreshold: float = 0.90,
) -> dict[str, Any]:
    """Run hardware breaking-point sweeps across Vth mismatch, PI trim, ADC bits, droop, and depth."""
    t0 = time.perf_counter()

    piTrimAblation: dict[str, Any] = {}
    for useTrim in (False, True):
        res = runAnalogInLoopTrain(
            seeds=seeds,
            numLayers=4,
            sigmaVthList=piTrimSigmas,
            adcBits=10,
            usePiTrim=useTrim,
        )
        piTrimAblation[f"piTrim_{'on' if useTrim else 'off'}"] = res["bySigmaVth"]

    adcDroopCliff: dict[str, Any] = {}
    s1BelowCliff: list[dict[str, Any]] = []
    bpBelowCliff: list[dict[str, Any]] = []
    for bits in adcList:
        for droop in droopList:
            key = f"adc{bits}_droop{droop:.3f}"
            res = runAnalogInLoopTrain(
                seeds=seeds,
                numLayers=4,
                sigmaVthList=(0.15,),
                adcBits=bits,
                usePiTrim=True,
                droopDecay=droop,
            )
            stats = res["bySigmaVth"]["0.15"]
            adcDroopCliff[key] = stats
            if stats["S1_cropOn"]["meanAcc"] < cliffThreshold:
                s1BelowCliff.append(
                    {"cell": key, "adcBits": bits, "droopDecay": droop, "S1_cropOn": stats["S1_cropOn"]["meanAcc"]}
                )
            if stats["BP_mismatched"]["meanAcc"] < cliffThreshold:
                bpBelowCliff.append(
                    {
                        "cell": key,
                        "adcBits": bits,
                        "droopDecay": droop,
                        "BP_mismatched": stats["BP_mismatched"]["meanAcc"],
                    }
                )

    deepAnalogScaling: dict[str, Any] = {}
    for depth in depthList:
        res = runAnalogInLoopTrain(
            seeds=seeds,
            numLayers=depth,
            sigmaVthList=(0.15,),
            adcBits=10,
            usePiTrim=True,
        )
        deepAnalogScaling[f"L{depth}"] = res["bySigmaVth"]["0.15"]

    return {
        "seeds": list(seeds),
        "cliffThreshold": cliffThreshold,
        "piTrimAblation": piTrimAblation,
        "adcDroopCliff": adcDroopCliff,
        "s1BelowCliff": s1BelowCliff,
        "bpBelowCliff": bpBelowCliff,
        "deepAnalogScaling": deepAnalogScaling,
        "elapsedSec": round(time.perf_counter() - t0, 2),
    }


if __name__ == "__main__":
    report = runTrack2BreakingPointSweep()
    out = Path("artifacts/t2AnalogBreakingPoint.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
