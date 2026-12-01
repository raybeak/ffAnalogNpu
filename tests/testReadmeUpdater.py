"""Tests for README.md timestamped probe result updater."""

from __future__ import annotations

import pathlib
import subprocess
import sys

from ffAnalogNpu.core.readmeUpdater import (
    END_MARKER,
    START_MARKER,
    updateReadmeWithResult,
)


def _sampleResult(layers: int = 16, acc: float = 0.95) -> dict:
    return {
        "L": layers,
        "bestEpoch": True,
        "clip": True,
        "dataset": "cluster",
        "analog": False,
        "adcBits": None,
        "sigmaVth": None,
        "crop": {"raw": 2, "prev": 2, "compute": 12},
        "seed": 42,
        "models": {
            "S1_cropOn": {
                "bestAcc": acc,
                "bestEpoch": 2,
                "bestMinRank": 6.0,
                "finalAcc": acc,
                "finalMinRank": 6.0,
                "elapsedMs": 120.0,
            }
        },
    }


def test_update_readme_appends_at_end_and_replaces_idempotently(tmp_path: pathlib.Path) -> None:
    readme = tmp_path / "README.md"
    readme.write_text("# Demo\n\nExisting content.\n", encoding="utf-8")

    updateReadmeWithResult(_sampleResult(16, 0.95), readmePath=readme, timestamp="2026-12-01T14:00:00+09:00")
    text1 = readme.read_text(encoding="utf-8")
    assert text1.startswith("# Demo\n\nExisting content.")
    assert text1.rstrip().endswith(END_MARKER)
    assert "2026-12-01T14:00:00+09:00" in text1
    assert "| Model | Best Acc | Final Acc | Final Min Rank | Elapsed |" in text1
    assert "| `S1_cropOn` | `0.9500 (ep 2)` | `0.9500` | `6.000` | `120.00 ms` |" in text1
    assert text1.count(START_MARKER) == 1

    # Second call must replace in-place, never duplicate
    updateReadmeWithResult(_sampleResult(256, 0.975), readmePath=readme, timestamp="2026-12-01T14:05:00+09:00")
    text2 = readme.read_text(encoding="utf-8")
    assert text2.count(START_MARKER) == 1
    assert text2.count(END_MARKER) == 1
    assert "2026-12-01T14:00:00+09:00" not in text2
    assert "2026-12-01T14:05:00+09:00" in text2
    assert "L=256" in text2


def test_entrypoint_cli_updates_readme_at_very_end(tmp_path: pathlib.Path) -> None:
    readme = tmp_path / "README.md"
    readme.write_text("# Header\n", encoding="utf-8")

    subprocess.run(
        [
            sys.executable,
            "-m",
            "ffAnalogNpu.core.depthProbe",
            "-L",
            "2",
            "--best-epoch",
            "--clip",
            "--dataset",
            "cluster",
            "--no-analog",
            "--epochs",
            "1",
            "--readme-path",
            str(readme),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    content = readme.read_text(encoding="utf-8")
    assert START_MARKER in content
    assert content.rstrip().endswith(END_MARKER)
    assert "L=2" in content
    assert "S1_cropOn" in content
