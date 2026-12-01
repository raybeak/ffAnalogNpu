"""Pre-allocated RAM Ring-Buffer Activation Streamer with zero disk write-back (Unit S2.1)."""

from __future__ import annotations

import numpy as np


class RingBufferActivationStreamer:
    """Zero-allocation pointer-based ring buffer slicing D=16 vectors into 4D row chunks."""

    def __init__(self, capacityChunks: int = 256, chunkWidth: int = 4) -> None:
        if capacityChunks < 4 or chunkWidth <= 0:
            raise ValueError("capacityChunks must be >= 4 and chunkWidth > 0")
        self.capacity = capacityChunks
        self.chunkWidth = chunkWidth
        self._buf = np.zeros((capacityChunks, chunkWidth), dtype=np.float32)
        self._head = 0
        self._tail = 0
        self._count = 0

    @property
    def bufferedChunks(self) -> int:
        return self._count

    def pushVector(self, vec: np.ndarray) -> int:
        """Slice 1D vector (multiple of chunkWidth) into ring buffer; overwrites oldest if full."""
        arr = np.asarray(vec, dtype=np.float32).reshape(-1)
        if arr.size % self.chunkWidth != 0:
            raise ValueError(f"Vector length {arr.size} must be multiple of {self.chunkWidth}")
        nChunks = arr.size // self.chunkWidth
        for i in range(nChunks):
            sl = arr[i * self.chunkWidth : (i + 1) * self.chunkWidth]
            self._buf[self._head] = sl
            self._head = (self._head + 1) % self.capacity
            if self._count == self.capacity:
                self._tail = (self._tail + 1) % self.capacity
            else:
                self._count += 1
        return nChunks

    def popChunk(self) -> np.ndarray | None:
        """Return a view of the next 4D chunk without allocating files or copies."""
        if self._count == 0:
            return None
        chunk = self._buf[self._tail]
        self._tail = (self._tail + 1) % self.capacity
        self._count -= 1
        return chunk
