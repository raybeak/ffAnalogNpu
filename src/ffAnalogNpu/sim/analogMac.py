"""4x4 Unipolar Single-Quadrant MOSFET Analog MAC Physics Twin (Unit S1.1)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class AnalogMacConfig:
    """Physical parameters for the 4x4 unipolar MOSFET + 100nF Cap + TIA crossbar."""

    vdd: float = 5.0
    vRef: float = 2.048
    maxDeltaVin: float = 0.100
    vGateMin: float = 2.8
    vGateMax: float = 5.0
    vThNominal: float = 0.7
    sigmaVthFrac: float = 0.0
    cGate: float = 100e-9
    rLeak: float = 1e9
    qInj: float = 3e-12
    vOsStd: float = 150e-6
    thermalNoiseStd: float = 2e-4
    adcBits: int = 12
    rFeedback: float = 1000.0
    betaMos: float = 2e-3
    tileReloadUs: float = 80.0


class UnipolarMosfetCrossbar4x4:
    """Single-quadrant (V_DS >= 0) 4x4 MOSFET crossbar with TIA and ADC quantization."""

    def __init__(self, cfg: AnalogMacConfig | None = None, seed: int = 42) -> None:
        self.cfg = cfg or AnalogMacConfig()
        self.rng = np.random.default_rng(seed)
        c = self.cfg
        self.vGateMid = 0.5 * (c.vGateMin + c.vGateMax)
        self.halfSpan = 0.5 * (c.vGateMax - c.vGateMin)
        self.vTh = c.vThNominal * (1.0 + self.rng.normal(0.0, c.sigmaVthFrac, size=(4, 4)))
        self.vOs = self.rng.normal(0.0, c.vOsStd, size=(4,)) if c.vOsStd > 0 else np.zeros(4)
        self.vGate = np.full((4, 4), self.vGateMid, dtype=np.float64)
        self.vTrim = np.zeros((4, 4), dtype=np.float64)
        self.wMaxAbs = 1.0
        self.saturationCount = 0

    def programWeights(self, wTile4x4: np.ndarray, vTrim: np.ndarray | None = None) -> None:
        """Affine-map signed 4x4 weights to [vGateMin, vGateMax] with optional Mux Q_inj."""
        c = self.cfg
        w = np.asarray(wTile4x4, dtype=np.float64)
        self.wMaxAbs = max(float(np.max(np.abs(w))), 1e-6)
        trim = self.vTrim if vTrim is None else np.asarray(vTrim, dtype=np.float64)
        vTarget = self.vGateMid + (w / self.wMaxAbs) * self.halfSpan + trim
        if c.qInj > 0.0:
            vTarget = vTarget + self.rng.normal(0.0, c.qInj / c.cGate, size=(4, 4))
        self.vGate = np.clip(vTarget, c.vGateMin, c.vGateMax)

    def applyDroop(self, dtSec: float) -> None:
        """Apply exponential RC leakage droop on the 100nF gate capacitors."""
        c = self.cfg
        tau = max(c.rLeak * c.cGate, 1e-12)
        decay = float(np.exp(-dtSec / tau))
        self.vGate = c.vRef + (self.vGate - c.vRef) * decay

    def readTiaAdc(self, deltaVin4: np.ndarray) -> np.ndarray:
        """Execute strictly unipolar (deltaVin >= 0) Deep Triode MAC + TIA + ADC read."""
        c = self.cfg
        dVin = np.asarray(deltaVin4, dtype=np.float64)
        if np.any(dVin < 0.0):
            raise ValueError("Unipolar crossbar requires deltaVin >= 0.0 (no quadrant reversal)")
        vDs = np.clip(dVin, 0.0, c.maxDeltaVin)
        vGs = self.vGate - c.vRef
        vOv = np.maximum(vGs - self.vTh, 0.0)
        iD = c.betaMos * np.maximum(vOv * vDs[None, :] - 0.5 * (vDs[None, :] ** 2), 0.0)
        iCol = np.sum(iD, axis=1)
        noise = self.rng.normal(0.0, c.thermalNoiseStd, size=(4,)) if c.thermalNoiseStd > 0 else 0.0
        vOut = c.vRef - c.rFeedback * iCol + self.vOs + noise
        self.saturationCount += int(np.sum((vOut < 0.2) | (vOut > c.vRef)))
        vClip = np.clip(vOut, 0.2, c.vRef)
        levels = float((1 << c.adcBits) - 1)
        span = c.vRef - 0.2
        return 0.2 + np.round(((vClip - 0.2) / span) * levels) * (span / levels)

    def _unipolarMac(self, xNonNeg: np.ndarray, xScale: float) -> np.ndarray:
        c = self.cfg
        dVin = (xNonNeg / xScale) * c.maxDeltaVin
        vQuant = self.readTiaAdc(dVin)
        iMeas = (c.vRef - vQuant) / c.rFeedback
        vOvMid = self.vGateMid - c.vRef - c.vThNominal
        iBase = c.betaMos * float(np.sum(vOvMid * dVin - 0.5 * (dVin ** 2)))
        return ((iMeas - iBase) / (c.betaMos * self.halfSpan * c.maxDeltaVin)) * xScale * self.wMaxAbs

    def matmul4x4(self, xRow4: np.ndarray, wTile4x4: np.ndarray | None = None) -> np.ndarray:
        """Signed 4x4 MAC via unipolar split (xPos, xNeg) and Option B offset subtraction."""
        if wTile4x4 is not None:
            self.programWeights(wTile4x4)
        x = np.asarray(xRow4, dtype=np.float64)
        xScale = max(float(np.max(np.abs(x))), 1e-6)
        xPos = np.maximum(x, 0.0)
        xNeg = np.maximum(-x, 0.0)
        out = np.zeros(4, dtype=np.float64)
        if np.any(xPos > 0.0):
            out += self._unipolarMac(xPos, xScale)
        if np.any(xNeg > 0.0):
            out -= self._unipolarMac(xNeg, xScale)
        return out

    def matmulTiled(self, xVec: np.ndarray, wMat: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
        """Tile arbitrary (D_out, D_in) matmul across 4x4 blocks and log reload latency."""
        dOut, dIn = wMat.shape
        out = np.zeros(dOut, dtype=np.float64)
        reloads = 0
        for r in range(0, dOut, 4):
            rEnd = min(r + 4, dOut)
            for cIdx in range(0, dIn, 4):
                cEnd = min(cIdx + 4, dIn)
                wTile = np.zeros((4, 4), dtype=np.float64)
                xTile = np.zeros(4, dtype=np.float64)
                wTile[: rEnd - r, : cEnd - cIdx] = wMat[r:rEnd, cIdx:cEnd]
                xTile[: cEnd - cIdx] = xVec[cIdx:cEnd]
                out[r:rEnd] += self.matmul4x4(xTile, wTile)[: rEnd - r]
                reloads += 1
        return out, {"tileReloads": float(reloads), "latencyUs": reloads * self.cfg.tileReloadUs}

    def matmulTiledFast(
        self, xVec: np.ndarray, wMat: np.ndarray
    ) -> tuple[np.ndarray, dict[str, float]]:
        """Vectorized 4x4 tiled MAC matching matmulTiled physics without Python tile loops."""
        outBatch, stats = self.matmulMatrixFast(np.asarray(xVec, dtype=np.float64)[None, :], wMat)
        return outBatch[0], stats

    def matmulMatrixFast(
        self, xBatch: np.ndarray, wMat: np.ndarray, droopDecay: float = 1.0
    ) -> tuple[np.ndarray, dict[str, float]]:
        """Vectorized batched (B, D_in) @ (D_out, D_in).T over 4x4 MOSFET crossbar tiles."""
        c = self.cfg
        xIn = np.atleast_2d(np.asarray(xBatch, dtype=np.float64))
        w = np.asarray(wMat, dtype=np.float64)
        bsz = xIn.shape[0]
        dOut, dIn = w.shape
        nR = (dOut + 3) // 4
        nC = (dIn + 3) // 4
        pOut, pIn = nR * 4, nC * 4

        wPad = np.zeros((pOut, pIn), dtype=np.float64)
        wPad[:dOut, :dIn] = w
        wTiles = wPad.reshape(nR, 4, nC, 4).transpose(0, 2, 1, 3)  # (nR, nC, 4, 4)

        xPad = np.zeros((bsz, pIn), dtype=np.float64)
        xPad[:, :dIn] = xIn
        xTiles = xPad.reshape(bsz, nC, 4)  # (B, nC, 4)

        wMaxAbs = np.maximum(np.max(np.abs(wTiles), axis=(-2, -1), keepdims=True), 1e-6)  # (nR, nC, 1, 1)
        vTarget = self.vGateMid + (wTiles / wMaxAbs) * self.halfSpan + self.vTrim[None, None, :, :]
        if c.qInj > 0.0:
            vTarget = vTarget + self.rng.normal(0.0, c.qInj / c.cGate, size=vTarget.shape)
        vGate = np.clip(vTarget, c.vGateMin, c.vGateMax)
        if droopDecay < 1.0:
            vGate = c.vRef + (vGate - c.vRef) * droopDecay

        vOv = np.maximum((vGate - c.vRef) - self.vTh[None, None, :, :], 0.0)  # (nR, nC, 4, 4)
        vOvMid = self.vGateMid - c.vRef - c.vThNominal
        levels = float((1 << c.adcBits) - 1)
        span = c.vRef - 0.2

        xScale = np.maximum(np.max(np.abs(xTiles), axis=-1, keepdims=True), 1e-6)  # (B, nC, 1)
        outTiles = np.zeros((bsz, nR, nC, 4), dtype=np.float64)

        for sign, xPhase in ((1.0, np.maximum(xTiles, 0.0)), (-1.0, np.maximum(-xTiles, 0.0))):
            active = np.any(xPhase > 0.0, axis=-1)  # (B, nC)
            if not np.any(active):
                continue
            dVin = np.clip((xPhase / xScale) * c.maxDeltaVin, 0.0, c.maxDeltaVin)  # (B, nC, 4)
            # Broadcast: vOv (1, nR, nC, 4, 4) with dVin (B, 1, nC, 1, 4)
            dV = dVin[:, None, :, None, :]
            iD = c.betaMos * np.maximum(vOv[None, ...] * dV - 0.5 * (dV ** 2), 0.0)
            iCol = np.sum(iD, axis=-1)  # (B, nR, nC, 4)
            noise = (
                self.rng.normal(0.0, c.thermalNoiseStd, size=iCol.shape)
                if c.thermalNoiseStd > 0.0
                else 0.0
            )
            vOut = c.vRef - c.rFeedback * iCol + self.vOs[None, None, None, :] + noise
            satMask = ((vOut < 0.2) | (vOut > c.vRef)) & active[:, None, :, None]
            self.saturationCount += int(np.sum(satMask))
            vClip = np.clip(vOut, 0.2, c.vRef)
            vQuant = 0.2 + np.round(((vClip - 0.2) / span) * levels) * (span / levels)
            iMeas = (c.vRef - vQuant) / c.rFeedback
            iBase = c.betaMos * np.sum(vOvMid * dVin - 0.5 * (dVin ** 2), axis=-1)  # (B, nC)
            mac = (
                (iMeas - iBase[:, None, :, None])
                / (c.betaMos * self.halfSpan * c.maxDeltaVin)
            ) * xScale[:, None, :, :] * wMaxAbs[None, ..., 0]
            outTiles += sign * mac * active[:, None, :, None]

        out = np.sum(outTiles, axis=2).reshape(bsz, pOut)[:, :dOut]
        reloads = float(nR * nC)
        return out, {"tileReloads": reloads, "latencyUs": reloads * c.tileReloadUs}
