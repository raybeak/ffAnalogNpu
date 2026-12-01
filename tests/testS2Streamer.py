"""Unit S2.1 verification tests for zero-writeback RAM Ring-Buffer Streamer."""

from __future__ import annotations

import os
import pathlib

import numpy as np

from ffAnalogNpu.runtime.chunkStreamer import RingBufferActivationStreamer


def _readProcWriteBytes() -> int:
    ioPath = pathlib.Path("/proc/self/io")
    if not ioPath.exists():
        return 0
    for line in ioPath.read_text(encoding="utf-8").splitlines():
        if line.startswith("write_bytes:"):
            return int(line.split(":")[1].strip())
    return 0


def test_ring_buffer_zero_disk_writeback_in_readonly_dir(tmp_path: pathlib.Path) -> None:
    roDir = tmp_path / "ro"
    roDir.mkdir()
    os.chmod(roDir, 0o555)
    origCwd = os.getcwd()
    try:
        os.chdir(roDir)
        streamer = RingBufferActivationStreamer(capacityChunks=64, chunkWidth=4)
        rng = np.random.default_rng(42)
        beforeBytes = _readProcWriteBytes()
        for _ in range(2500):
            v = rng.normal(0.0, 1.0, size=(16,)).astype(np.float32)
            assert streamer.pushVector(v) == 4
            for _ in range(4):
                c = streamer.popChunk()
                assert c is not None and c.shape == (4,)
        afterBytes = _readProcWriteBytes()
        assert afterBytes - beforeBytes == 0
        assert streamer.bufferedChunks == 0
    finally:
        os.chdir(origCwd)
        os.chmod(roDir, 0o755)
