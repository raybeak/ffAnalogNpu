"""Framed binary transport protocol (USB-CDC / SPI) & Loopback UNO Q Mock (Unit S2.2)."""

from __future__ import annotations

import struct
import time

import numpy as np

from ffAnalogNpu.sim.analogMac import UnipolarMosfetCrossbar4x4

SYNC_BYTE = 0xA5
CMD_MAC_4X4 = 0x01
CMD_REFRESH_LUT = 0x02
CMD_CAL_4PULSE = 0x03
CMD_OPTICAL_PWM = 0x04


def crc8(data: bytes) -> int:
    """Standard CRC-8 (poly 0x07) for deterministic packet integrity."""
    crc = 0
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = ((crc << 1) ^ 0x07) & 0xFF if (crc & 0x80) else (crc << 1) & 0xFF
    return crc


def encodeFrame(cmd: int, seq: int, payload: bytes) -> bytes:
    """Encode framed packet: SYNC(1) | CMD(1) | SEQ(1) | LEN(1) | PAYLOAD | CRC8(1)."""
    if len(payload) > 255:
        raise ValueError("Payload exceeds 255 bytes")
    header = bytes([SYNC_BYTE, cmd & 0xFF, seq & 0xFF, len(payload)])
    body = header + payload
    return body + bytes([crc8(body)])


def decodeFrame(frame: bytes) -> tuple[int, int, bytes]:
    """Validate SYNC and CRC-8 and return (cmd, seq, payload)."""
    if len(frame) < 5 or frame[0] != SYNC_BYTE:
        raise ValueError("Invalid frame header or length")
    length = frame[3]
    if len(frame) != 5 + length:
        raise ValueError("Frame length mismatch")
    expected = crc8(frame[:-1])
    if frame[-1] != expected:
        raise ValueError(f"CRC-8 mismatch: got {frame[-1]:#x}, expected {expected:#x}")
    return frame[1], frame[2], frame[4:-1]


class TransportTimeoutError(TimeoutError):
    """Raised when UNO Q endpoint does not respond within timeout window."""


class LoopbackUnoQTransport:
    """In-memory deterministic loopback transport backed by UnipolarMosfetCrossbar4x4."""

    def __init__(
        self,
        xbar: UnipolarMosfetCrossbar4x4,
        timeoutMs: float = 50.0,
        maxRetries: int = 1,
    ) -> None:
        self.xbar = xbar
        self.timeoutMs = timeoutMs
        self.maxRetries = maxRetries
        self._seq = 0
        self.injectCorruptNext = False
        self.simulateDeadLink = False
        self.retryCount = 0

    def _exchangeRaw(self, frame: bytes) -> bytes:
        t0 = time.perf_counter()
        if self.simulateDeadLink:
            if (time.perf_counter() - t0) * 1000.0 <= self.timeoutMs:
                raise TransportTimeoutError("UNO Q link unresponsive (timeout)")
        cmd, seq, payload = decodeFrame(frame)
        if cmd == CMD_MAC_4X4:
            x4 = np.array(struct.unpack("<4f", payload), dtype=np.float64)
            y4 = self.xbar.matmul4x4(x4)
            respPayload = struct.pack("<4f", *[float(v) for v in y4])
        elif cmd == CMD_OPTICAL_PWM:
            respPayload = payload[:2]
        else:
            respPayload = b"\x00"
        resp = encodeFrame(cmd, seq, respPayload)
        if self.injectCorruptNext:
            self.injectCorruptNext = False
            corrupted = bytearray(resp)
            corrupted[-1] ^= 0xFF
            return bytes(corrupted)
        return resp

    def executeMac4x4(self, xRow4: np.ndarray) -> np.ndarray:
        """Send 4-float row vector over framed protocol with CRC validation and 1 retry."""
        payload = struct.pack("<4f", *[float(v) for v in xRow4])
        lastErr: Exception | None = None
        for attempt in range(self.maxRetries + 1):
            self._seq = (self._seq + 1) & 0xFF
            req = encodeFrame(CMD_MAC_4X4, self._seq, payload)
            try:
                resp = self._exchangeRaw(req)
                cmd, seq, respPayload = decodeFrame(resp)
                if cmd != CMD_MAC_4X4 or seq != self._seq:
                    raise ValueError("Response cmd/seq mismatch")
                return np.array(struct.unpack("<4f", respPayload), dtype=np.float64)
            except (ValueError, TransportTimeoutError) as exc:
                lastErr = exc
                if attempt < self.maxRetries:
                    self.retryCount += 1
        assert lastErr is not None
        raise lastErr
