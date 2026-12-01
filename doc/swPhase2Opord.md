# Phase 2 Atomic OPORD for Orchestrator (`Neon`): Option B & Option C

## 0. Orchestrator Standing Orders (`Neon`)
- Execute units strictly in order: **`Unit B1` -> `Unit B2` -> `Unit B3` -> `Unit C1` -> `Unit C2`**.
- **TDD Gate Rule**: Never advance to Unit $N+1$ until Unit $N$'s `OUT State` automated command returns `exit 0` and full regression `.venv/bin/pytest -q` remains green.
- **Standalone Invariant**: Zero OS-specific shell hooks, local home paths, or sibling-directory references in any new code or doc. Zero plaintext secrets on disk or in JSON reports.
- **Optional Worker Delegation**: If delegating any single helper (`<= 85 LOC`) to `pi-shell`, enforce `--no-tools --no-mcp --no-session --thinking off` + AST import/call allowlist gate before running `pytest`.

---

## Unit B1 — Vectorized Fast Analog Tile Twin
- **Target Files**: `src/ffAnalogNpu/sim/analogMac.py` (additive method), `tests/testB1AnalogSpeed.py` (new).
- **IN State**: `main` clean (`34 passed`); `tests/testS1AnalogMac.py` passes (`exit 0`).
- **Internal Logic**:
  1. Add `matmulTiledFast(self, xVec: np.ndarray, wMat: np.ndarray)` (and batch variant `matmulMatrixFast(self, xBatch: np.ndarray, wMat: np.ndarray)`) to `UnipolarMosfetCrossbar4x4` that pads `(D_out, D_in)` to multiples of `4`, reshapes into `(nRowTiles, nColTiles, 4, 4)`, and executes the exact Deep Triode + TIA + ADC quantization + Option B offset subtraction equations in vectorized NumPy without per-tile Python loops.
  2. Keep existing `matmul4x4()` and `matmulTiled()` signatures and behavior 100% unchanged.
  3. **Hard Prohibitions**: Do not alter `AnalogMacConfig` defaults; do not bypass unipolar `deltaVin >= 0` split or `saturationCount` tracking.
- **OUT State (Verification Gate)**:
  - `.venv/bin/pytest -q tests/testS1AnalogMac.py tests/testB1AnalogSpeed.py` exits `0`.
  - Gate assertions inside `testB1AnalogSpeed.py`:
    - Zero-noise `12-bit` parity between `matmulTiled()` and `matmulTiledFast()` is `< 1e-9` max abs error.
    - `matmulTiledFast()` achieves `>= 3.0x` speedup over `matmulTiled()` on a `(16, 16)` layer across 100 samples.

---

## Unit B2 — Fair Nonlinear Spiral & Continuous Regression Stress Benchmark
- **Target Files**: `src/ffAnalogNpu/core/stressBench.py` (new), `tests/testB2StressBench.py` (new), `artifacts/b2StressBench.json` (generated).
- **IN State**: `Unit B1` passed (`exit 0`).
- **Internal Logic**:
  1. Implement `BpAdamBaseline(width=16, numLayers=2, outDim=4, task="classification"|"regression", seed=42)` using He-init + Adam (`lr=0.01, beta1=0.9, beta2=0.999`) so BP is a fair, non-handicapped upper bound.
  2. Implement `FfModelS3Scheduled(FfModelS3)` (or extend `FfModelS3` cleanly) with cosine `sigmaXi` decay, EMA momentum (`beta=0.8`), and continuous `regression` mode (`R = -MSE(y_hat, y_true)` where `y_hat` is the 4-group goodness or linear readout).
  3. Run two stress tasks across seeds `(42, 101, 202)`:
     - **Task 1 (Hard Nonlinear `spiral`, `L=4`, `epochs=24`)**: Compare `BP_Adam` vs `S1_cropOn` vs `S2_dopamine` vs `S3_scheduled`.
     - **Task 2 (Continuous 4D Nonlinear `regression`, `y = sin(W_true x) + 0.3 x^2`, `L=2`, `epochs=24`)**: Compare `BP_Adam` (MSE) vs `S3_scheduled` (zero Backprop, zero negative samples, pure 2-Pt RPE + depth-$\log$ scaling).
  4. Write structured summary to `artifacts/b2StressBench.json`.
  5. **Hard Prohibitions**: Do not cherry-pick seeds; do not handicap `BP_Adam` with broken init/LR.
- **OUT State (Verification Gate)**:
  - `.venv/bin/pytest -q tests/testB2StressBench.py` exits `0`.
  - Gate assertions:
    - On `spiral`: `BP_Adam` `>= 0.60`, `S1_cropOn` `>= 0.55`, `S3_scheduled` `>= 0.35`.
    - On `regression`: `S3_scheduled` reduces test MSE by `>= 40%` relative to untrained epoch-0 MSE (proving task-agnostic continuous learning without Backprop).

---

## Unit B3 — True Analog-in-the-Loop On-the-Go Training
- **Target Files**: `src/ffAnalogNpu/sim/analogTrain.py` (new), `tests/testB3AnalogTrain.py` (new), `artifacts/b3AnalogTrain.json` (generated).
- **IN State**: `Unit B2` passed (`exit 0`).
- **Internal Logic**:
  1. Implement `trainAnalogInLoop(modelKind, xbarCfg, usePiTrim=True, seed=42, numLayers=4)` where **every training forward pass** executes through `UnipolarMosfetCrossbar4x4.matmulTiledFast()` (with `sigmaVthFrac in (0.10, 0.15)`, `adcBits=10`, and `100 nF` RC droop between mini-batches):
     - For `BP_mismatched`: forward pass uses the physical mismatched crossbar; backward pass uses nominal digital `W` (modeling real hardware without exact per-FET $V_{th}$ knowledge).
     - For `S1_cropOn`, `S2_dopamine`, `S3_perturb`: local FF updates use the actual noisy analog forward activations/goodness directly (model-free adaptation).
  2. Run `1-Hot 4-Pulse PI Trim` periodically when `usePiTrim=True` and log accuracy degradation vs. ideal digital training into `artifacts/b3AnalogTrain.json`.
  3. **Hard Prohibitions**: Never expose `xbar.vTh` to `BP_mismatched` backward pass or to `OneHotPerCellPiTrim`.
- **OUT State (Verification Gate)**:
  - `.venv/bin/pytest -q tests/testB3AnalogTrain.py` exits `0`.
  - Gate assertions:
    - Under `sigmaVthFrac=0.10`, `adcBits=10`, `L=4`: `S1_cropOn` and `S2_dopamine` trained analog-in-the-loop achieve `>= 0.90` test accuracy on `cluster`.
    - Under `sigmaVthFrac=0.15`, `S1_cropOn` beats or matches `BP_mismatched` with lower variance.

---

## Unit C1 — Live-Ready Meta-Calibrator Stress Harness (Offline CI Gate)
- **Target Files**: `src/ffAnalogNpu/calib/liveEval.py` (new), `tests/testC1LiveEval.py` (new).
- **IN State**: `Unit B3` passed (`exit 0`).
- **Internal Logic**:
  1. Build `runLiveCalibEval(backendKind: str = "oracle", seed: int = 42, nCycles: int = 14)` wrapping `SafeAdvisoryCalibrator` around vendored `stressTrajectory.py`'s 4-phase escalating shock (`clean -> subgroup_drift -> label_swap -> compound_shock`) and comparing against `PerGroupPidCalibrator` baseline.
  2. Support pluggable `backendKind`:
     - `"oracle"`: `DeterministicRuleOracle` (offline CI default).
     - `"flaky_mock"`: injects 30% malformed JSON, 20% toxic out-of-bounds deltas, and simulated timeout (for adversarial CI).
     - `"openai"`: `OpenAiCompatibleBackend` (reads `LLM_API_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` from env).
     - `"pi"`: `PiCliBackend` (reads `PI_MODEL` from env).
  3. Record 6 hard metrics per run: `endTestAcc`, `peakTestAcc`, `parseSuccessRate`, `rollbackCount`, `watchdogTripped`, `p99CallMs`.
  4. **Hard Prohibitions**: Never write `LLM_API_KEY`, env values, or raw sample vectors into output JSON; never allow uncaught network/parse exceptions to crash the trajectory loop.
- **OUT State (Verification Gate)**:
  - `.venv/bin/pytest -q tests/testC1LiveEval.py` exits `0`.
  - Gate assertions:
    - `oracle` achieves `endTestAcc >= PerGroupPidCalibrator` and `parseSuccessRate == 1.0`.
    - `flaky_mock` completes all 14 cycles with `0` crashes, `rollbackCount >= 1`, and `0` PII/secret strings in serialized report.

---

## Unit C2 — Bounded Live LLM Stress Run & Final Sign-Off
- **Target Files**: `artifacts/c2LiveCalibReport.json` (generated), `README.md` (optional link update).
- **IN State**: `Unit C1` passed (`exit 0`); full suite `.venv/bin/pytest -q` passes (`exit 0`).
- **Internal Logic**:
  1. Run offline baseline comparison (`oracle` + `flaky_mock` vs `PerGroupPidCalibrator`) and save to `artifacts/c2LiveCalibReport.json`.
  2. `[MANUAL / OPT-IN LIVE]`: If a live backend is configured (`Ollama` reachable at `LLM_API_BASE_URL` or `PI_MODEL` + key available via caller environment), run `.venv/bin/python -m ffAnalogNpu.calib.liveEval --backend <openai|pi> --out artifacts/c2LiveCalibReport.json`.
  3. **Hard Prohibitions**: Never commit `.env` or secret values; never fail offline CI if no live LLM server is running.
- **OUT State (Verification Gate)**:
  - Automated gate: `.venv/bin/pytest -q` exits `0` across all `S0 + S1 + S2 + B1..B3 + C1` tests + zero-coupling grep returns `0` hits.
  - `[MANUAL]` live gate (when live endpoint is active): `parseSuccessRate >= 0.80`, `0` uncaught exceptions, and `SafeAdvisoryCalibrator` matches or beats `PerGroupPidCalibrator` (or safely rolls back without divergence).
