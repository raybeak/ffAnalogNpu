"""Unit S2.2 verification tests for CRC-8 framed transport & Loopback UNO Q Mock."""

from __future__ import annotations

import numpy as np
import pytest

from ffAnalogNpu.runtime.transport import (
    CMD_MAC_4X4,
    LoopbackUnoQTransport,
    TransportTimeoutError,
    decodeFrame,
    encodeFrame,
)
from ffAnalogNpu.sim.analogMac import AnalogMacConfig, UnipolarMosfetCrossbar4x4


def test_frame_codec_roundtrip_and_crc_detection() -> None:
    frame = encodeFrame(CMD_MAC_4X4, 7, b"\x01\x02\x03\x04")
    cmd, seq, payload = decodeFrame(frame)
    assert (cmd, seq, payload) == (CMD_MAC_4X4, 7, b"\x01\x02\x03\x04")

    corrupted = bytearray(frame)
    corrupted[4] ^= 0x01
    with pytest.raises(ValueError, match="CRC-8"):
        decodeFrame(bytes(corrupted))


def test_loopback_mac_parity_retry_and_timeout() -> None:
    xbar = UnipolarMosfetCrossbar4x4(
        AnalogMacConfig(sigmaVthFrac=0.0, qInj=0.0, vOsStd=0.0, thermalNoiseStd=0.0, adcBits=12),
        seed=42,
    )
    w = np.eye(4, dtype=np.float64) * 0.5
    xbar.programWeights(w)
    tp = LoopbackUnoQTransport(xbar, timeoutMs=50.0, maxRetries=1)

    x = np.array([0.8, -0.4, 0.2, 0.6])
    y = tp.executeMac4x4(x)
    assert np.allclose(y, w @ x, atol=0.03)

    # Single CRC corruption must recover on retry
    tp.injectCorruptNext = True
    y2 = tp.executeMac4x4(x)
    assert tp.retryCount == 1
    assert np.allclose(y2, w @ x, atol=0.03)

    # Dead link must raise deterministic timeout
    tp.simulateDeadLink = True
    with pytest.raises(TransportTimeoutError):
        tp.executeMac4x4(x)
