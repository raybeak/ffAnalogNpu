"""Idempotent README.md updater appending latest probe results as a Markdown table."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import re
from typing import Any

START_MARKER = "<!-- LATEST_PROBE_START -->"
END_MARKER = "<!-- LATEST_PROBE_END -->"


def _defaultReadmePath() -> Path:
    return Path(__file__).resolve().parents[3] / "README.md"


def formatProbeSection(result: dict[str, Any], timestamp: str | None = None) -> str:
    """Format a compact Markdown table summarizing the latest probe run."""
    ts = timestamp or datetime.now().astimezone().isoformat(timespec="seconds")
    crop = result.get("crop", {})
    analogTag = f"analog (adc={result.get('adcBits')}b, vth={result.get('sigmaVth')})" if result.get("analog") else "digital"
    lines = [
        START_MARKER,
        "---",
        "",
        "## Latest Entrypoint Result",
        "",
        f"- **Timestamp**: `{ts}`",
        (
            f"- **Config**: `L={result['L']}` | `bestEpoch={result['bestEpoch']}` | "
            f"`clip={result['clip']}` | `dataset={result.get('dataset', 'cluster')}` | "
            f"`{analogTag}` | `crop={crop.get('raw', 2)}/{crop.get('prev', 2)}/{crop.get('compute', 12)}` | "
            f"`seed={result.get('seed', 42)}`"
        ),
        "",
        "| Model | Best Acc | Final Acc | Final Min Rank | Elapsed |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for name, m in result["models"].items():
        bestStr = f"{m['bestAcc']:.4f} (ep {m['bestEpoch']})" if "bestAcc" in m else "—"
        lines.append(
            f"| `{name}` | `{bestStr}` | `{m['finalAcc']:.4f}` | `{m['finalMinRank']:.3f}` | `{m['elapsedMs']:.2f} ms` |"
        )
    lines.append(END_MARKER)
    return "\n".join(lines) + "\n"


def updateReadmeWithResult(
    result: dict[str, Any],
    readmePath: Path | None = None,
    timestamp: str | None = None,
) -> Path:
    """Update or append the latest probe section at the very end of README.md."""
    target = readmePath if readmePath is not None else _defaultReadmePath()
    text = target.read_text(encoding="utf-8") if target.exists() else ""
    block = formatProbeSection(result, timestamp=timestamp)
    pattern = re.compile(
        rf"{re.escape(START_MARKER)}.*?{re.escape(END_MARKER)}\s*",
        flags=re.DOTALL,
    )
    if pattern.search(text):
        cleaned = pattern.sub("", text).rstrip()
    else:
        cleaned = text.rstrip()
    updated = (cleaned + "\n\n" + block) if cleaned else block
    target.write_text(updated, encoding="utf-8")
    return target
