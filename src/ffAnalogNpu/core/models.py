"""Facade re-exporting atomic BP and FF models (Unit S0.2)."""

from ffAnalogNpu.core.bpBaseline import BpMlpBaseline, makeInputProjector
from ffAnalogNpu.core.ffDopamine import FfModelS2, FfModelS3
from ffAnalogNpu.core.ffS1 import FfModelS1

__all__ = [
    "BpMlpBaseline",
    "FfModelS1",
    "FfModelS2",
    "FfModelS3",
    "makeInputProjector",
]
