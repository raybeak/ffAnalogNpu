"""Tests for interactive and CLI depthProbe runner (axes 1, 2, 3)."""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

from ffAnalogNpu.core.depthProbe import runDepthProbe


@pytest.mark.parametrize("bestEpoch,clip", [(True, True), (False, False)])
def test_run_depth_probe_modes(bestEpoch: bool, clip: bool) -> None:
    res = runDepthProbe(numLayers=4, bestEpoch=bestEpoch, clip=clip, nTrain=80, nTest=40, epochs=2)
    assert res["L"] == 4
    assert res["bestEpoch"] is bestEpoch
    assert res["clip"] is clip
    assert set(res["models"].keys()) == {"BP", "S1_cropOff", "S1_cropOn", "S2_dopamine", "S3_perturb"}
    s1 = res["models"]["S1_cropOn"]
    assert 0.0 <= s1["finalAcc"] <= 1.0
    if bestEpoch:
        assert "bestAcc" in s1 and "bestEpoch" in s1 and "bestMinRank" in s1
    else:
        assert "bestAcc" not in s1


@pytest.mark.parametrize("dataset", ["spiral", "drift"])
def test_depth_probe_dataset_axes_and_crop_ratios(dataset: str) -> None:
    res = runDepthProbe(
        numLayers=4,
        bestEpoch=True,
        clip=True,
        dataset=dataset,
        rawCrop=4,
        prevCrop=4,
        nTrain=80,
        nTest=40,
        epochs=2,
    )
    assert res["dataset"] == dataset
    assert res["crop"] == {"raw": 4, "prev": 4, "compute": 8}
    assert res["models"]["S1_cropOn"]["bestAcc"] >= 0.0


def test_depth_probe_analog_twin_axis() -> None:
    res = runDepthProbe(
        numLayers=2,
        bestEpoch=False,
        clip=True,
        dataset="cluster",
        analog=True,
        adcBits=8,
        sigmaVth=0.10,
        nTrain=80,
        nTest=40,
        epochs=2,
    )
    assert res["analog"] is True
    assert res["adcBits"] == 8
    assert res["models"]["S1_cropOn"]["finalAcc"] >= 0.5


def test_depth_probe_interactive_stdin_and_cli() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "ffAnalogNpu.core.depthProbe", "--epochs", "2", "--no-update-readme"],
        input="4\ntrue\nfalse\ncluster\nfalse\n",
        text=True,
        capture_output=True,
        check=True,
    )
    jsonStart = proc.stdout.index("{")
    data = json.loads(proc.stdout[jsonStart:])
    assert data["L"] == 4
    assert data["bestEpoch"] is True
    assert data["clip"] is False
    assert data["dataset"] == "cluster"
    assert data["analog"] is False
