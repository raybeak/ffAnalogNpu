# Software Track OPORD: `Neon` Orchestrator & Zero-Trust `pi-shell` Workers

## 1. Command, Control & Zero-Trust Containment Rules

- **Orchestrator & Gatekeeper (`Neon`)**:
  - Authors canonical type contracts (`src/ffAnalogNpu/types.py`) and unit test suites (`tests/test*.py`) **before** invoking any worker (Red-Green TDD).
  - Pipes **only** the approved contract and unit prompt via stdin into `pi-shell`.
  - Runs an **AST Security & Import Allowlist Gate** on worker output before writing to disk or running `pytest`.
  - Executes all `.venv/bin/pytest` verification gates, inspects `git diff`, and performs rollbacks on failure. **Never trust worker prose or self-reported test claims.**
- **Code Workers (`pi-shell` — Untrusted External Models)**:
  - Primary Coder: `${PI_CODER_MODEL:-<provider/coder-model>}` (`--thinking off`, `<= 85 LOC` per call).
  - Secondary Reviewer / Fallback Coder: `${PI_REVIEW_MODEL:-<provider/review-model>}` (`--thinking off`).
  - **Mandatory Hermetic Flags**: `--no-session --no-mcp --no-extensions --no-skills --no-prompt-templates --no-context-files --no-tools`.
  - Workers have **zero** filesystem read/write/exec tools, zero access to `~/.ssh` or `.env*`, and produce **exactly one pure Python module ($\le 85$ LOC)** on stdout per invocation.

### Canonical Worker Invocation & AST Gate Template (Run by `Neon`)

```bash
set -euo pipefail
# Inject API credentials via your environment (e.g., standard env vars or local secret runner)
raw_out="$(mktemp)"
clean_py="$(mktemp)"
trap 'rm -f "$raw_out" "$clean_py"' EXIT

cat src/ffAnalogNpu/types.py | timeout -k 5 120 pi -p \
  --no-session --no-mcp --no-extensions --no-skills \
  --no-prompt-templates --no-context-files --no-tools \
  --model "${PI_CODER_MODEL:?Set PI_CODER_MODEL}" --thinking off -- \
  "$(cat <<'PROMPT'
Output ONLY valid Python source code (no markdown prose outside a single ```python block) implementing <TARGET_MODULE> strictly matching the piped types.py contract and rules: <UNIT_SPEC>.
PROMPT
)" >"$raw_out"

# Neon AST Security & Syntax Gate (blocks rogue imports/calls before pytest)
.venv/bin/python - "$raw_out" "$clean_py" <<'PY'
import ast, re, sys
raw = open(sys.argv[1], encoding="utf-8").read()
m = re.search(r"```(?:python)?\s*(.*?)\s*```", raw, flags=re.DOTALL)
code = m.group(1) if m else raw
tree = ast.parse(code)
BANNED_MODULES = {"os", "subprocess", "sys", "socket", "urllib", "http", "shutil", "pathlib", "ctypes", "pickle"}
BANNED_CALLS = {"eval", "exec", "compile", "__import__", "open"}
for node in ast.walk(tree):
    if isinstance(node, ast.Import):
        for n in node.names:
            if n.name.split(".")[0] in BANNED_MODULES:
                raise SystemExit(f"BLOCKED IMPORT: {n.name}")
    elif isinstance(node, ast.ImportFrom) and node.module:
        if node.module.split(".")[0] in BANNED_MODULES:
            raise SystemExit(f"BLOCKED FROM-IMPORT: {node.module}")
    elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        if node.func.id in BANNED_CALLS:
            raise SystemExit(f"BLOCKED CALL: {node.func.id}")
open(sys.argv[2], "w", encoding="utf-8").write(code.rstrip() + "\n")
PY
```

*(Note: Only `Unit S2.1` and `Unit S2.3` explicitly permit `os`/`multiprocessing` in a Unit-specific allowlist audited line-by-line by `Neon`.)*

---

## 2. Atomic Execution Units (`Stage S0` -> `Stage S1` -> `Stage S2`)

Never proceed to Unit $N+1$ until Unit $N$ passes its **OUT State** gate (`exit 0`).

---

### Unit S0.0 — Canonical Types & Protocol Freeze (`Neon` Only)
- **Owner**: `Neon` (direct author; no external worker).
- **Target Files**: `src/ffAnalogNpu/types.py`, `tests/testS0Types.py`.
- **IN State**: `.venv` active (`numpy`, `pytest` installed); vendored `src/llmCalibratorSim/` present.
- **Internal Logic**:
  1. Define frozen dataclasses and `Protocol` interfaces: `CanonicalConfig` (`D=16, C=4, featureDim=32, seeds=(42, 101, 202)`), `LayerTelemetry`, `StepResult`, `ClassifierProtocol` (`predict`, `trainStep`, `getHiddenActivations`), and `MacBackendProtocol` (`matmul4x4`).
  2. **Hard Prohibitions**: Do not introduce external OS or sibling-repo dependencies.
- **OUT State (Verification Gate)**:
  - `.venv/bin/pytest -q tests/testS0Types.py` exits `0`.

---

### Unit S0.1 — Core FF Primitives: L2-Norm, Goodness, Crop Skip & Depth Log
- **Owner**: Worker `glm-5.3` (`--no-tools`) $\to$ Reviewer `deepseek-v4.1` (`--no-tools`) $\to$ Gatekeeper `Neon`.
- **Target Files**: `src/ffAnalogNpu/core/layers.py` (worker), `tests/testS0Layers.py` (`Neon`).
- **IN State**: `Unit S0.0` passed (`exit 0`).
- **Internal Logic**:
  1. Implement pure NumPy functions:
     - `l2Normalize(x, eps=1e-8)`: non-centered $\hat{x} = x / (\|x\|_2 + \epsilon)$ along `axis=-1`.
     - `classGroupGoodness(h, numClasses=4)`: splits `D=16` into `4` groups of `4`, computes $g_c = \frac{1}{4}\sum_{i \in G_c} h_i^2$.
     - `FixedCropSkip`: deterministic seeded index selector assembling `[crop(x_raw, k_x), crop(h_prev, k_h), h_comp] -> D=16` when `enabled=True`, or pure `h_comp (D=16)` when `enabled=False`.
     - `depthLogScale(layerIdx1Based, totalLayers)`: returns $\frac{\log(\ell + 1)}{\log(L + 1)}$; raises `ValueError` if `layerIdx1Based < 1`.
     - `effectiveRank(H, eps=1e-12)`: singular-value Shannon entropy $\exp(-\sum p_i \log p_i)$ on batch activation matrix `H`.
  2. **Hard Prohibitions**: Never center activations before goodness (`LayerNorm` mean-subtraction prohibited); never allow `0`-indexed layer index; zero imports outside `numpy`, `typing`, `dataclasses`, `math`, `ffAnalogNpu.types`.
- **OUT State (Verification Gate)**:
  - `.venv/bin/pytest -q tests/testS0Layers.py` exits `0` (verifies `g.std() > 0`, `depthLogScale(1, L) > 0`, exact `[B, 16]` shape on crop on/off, `effectiveRank(eye(16)) == 16.0`).

---

### Unit S0.2 — Atomic Learning Modes (`BP`, `S1`, `S2`, `S3`)
- **Owner**: Worker `glm-5.3` (`--no-tools`) $\to$ Gatekeeper `Neon`.
- **Target Files**: `src/ffAnalogNpu/core/models.py` (worker, split into `<180 LOC` clean classes), `tests/testS0Models.py` (`Neon`).
- **IN State**: `Unit S0.1` passed (`exit 0`).
- **Internal Logic**:
  1. Implement fixed seeded input projector `32D -> 16D` shared identically across `BP`, `S1`, `S2`, `S3`.
  2. `BpMlpBaseline`: 2–4 layer `D=16` ReLU + Softmax Cross-Entropy MLP in pure NumPy (analytical backprop upper bound).
  3. `FfModelS1`: Multi-layer `CwComp + SymBa` ($L = \log(1 + \exp(\alpha(g_{neg} - g_{pos})))$), 1-pass `argmax_c g_c` inference, local outer-product update, optional `FixedCropSkip`.
  4. `FfModelS2`: Subclasses/wraps `FfModelS1`; scales layer $\ell$ update by $m_\ell(t) = \text{depthLogScale}(\ell, L) \cdot \text{clip}(1 - R_t, 0.0, 1.0) \ge 0$ (never negative).
  5. `FfModelS3`: Two-Point Antithetic Node Perturbation ($+\xi, -\xi$) with signed RPE $\tilde{M}_t = \tanh((R_+ - R_-)/(\sigma_R + \epsilon)) \in [-1, 1]$ and `depthLogScale`, gradient norm clipping.
  6. **Hard Prohibitions**: No backprop graph or downstream weight access inside `FfModelS1/S2/S3`; no negative multiplier on `SymBa` direction in `S2`.
- **OUT State (Verification Gate)**:
  - `.venv/bin/pytest -q tests/testS0Models.py` exits `0` (verifies loss decreases and accuracy beats random `> 0.60` within 5 epochs on toy cluster batch for all 4 models, and confirms `S2` multiplier is strictly $\ge 0$).

---

### Unit S0.3 — Stage S0 3-Seed Benchmark & Ablation Runner
- **Owner**: Worker `glm-5.3` (`--no-tools`) $\to$ Gatekeeper `Neon` (adds controlled JSON artifact writer in runner entry).
- **Target Files**: `src/ffAnalogNpu/core/benchmarkS0.py`, `tests/testS0Benchmark.py`.
- **IN State**: `Unit S0.2` passed (`exit 0`).
- **Internal Logic**:
  1. Evaluate `BP`, `Mode A` (copied `ForwardForwardClassifier`), `S1 (crop=False)`, `S1 (crop=True)`, `S2`, and `S3` across seeds `(42, 101, 202)` and depths `L in (2, 4)` on copied `SyntheticClusterDataset`.
  2. Compute 3-seed mean accuracy, min/max/std, 95% CI, per-layer `effectiveRank`, convergence cycles, and wall-clock/MAC count.
  3. **Hard Prohibitions**: Do not cherry-pick seeds; do not alter `SyntheticClusterDataset`.
- **OUT State (Verification Gate)**:
  - `.venv/bin/pytest -q tests/testS0Benchmark.py` exits `0` (verifies `S1/S2` 2-layer mean accuracy $\ge 0.90 \times \text{BP}$, hidden `effectiveRank >= 8.0`, and writes `artifacts/s0Benchmark.json`).

---

### Unit S1.1 — 4x4 Unipolar MOSFET Physics Twin
- **Owner**: Worker `glm-5.3` (`--no-tools`) $\to$ Gatekeeper `Neon`.
- **Target Files**: `src/ffAnalogNpu/sim/analogMac.py`, `tests/testS1AnalogMac.py`.
- **IN State**: `Unit S0.3` passed (`exit 0`).
- **Internal Logic**:
  1. Implement `UnipolarMosfetCrossbar4x4` matching `hardwarePlan.md`:
     - $V_{DD}=5.0\,\text{V}$, $V_{ref}=2.048\,\text{V}$, $\Delta V_{in} \in [0, 0.100]\,\text{V}$ (12-bit input DAC + $1/20.48$ attenuator), $V_{gate} \in [2.8, 5.0]\,\text{V}$, `ALD1106` Triode current with quadratic $\frac{1}{2}V_{DS}^2$ nonlinearity.
     - Affine mapper `shadowWeightsToGateVolts(W_tile)` + Option B digital baseline offset subtraction.
     - Configurable $\sigma_{V_{th}}/V_{ov}$, `100 nF` exponential RC droop over $\Delta t$, `TMUX1108` $\Delta V_{inj}$, `OPA2340` $V_{os}$ + thermal noise, and configurable `adcBits` (`6..12`).
     - Tile scheduler supporting both `weight_stationary` (`4x4`) and `tiled_16` (`16x16` via 16 tile reloads with charging/settling time accumulator).
  2. **Hard Prohibitions**: Never allow $\Delta V_{in} < 0$ (must assert unipolar $\ge 0$, splitting signed inputs into `x_pos, x_neg` passes at the caller boundary); never clip silently without incrementing saturation counter.
- **OUT State (Verification Gate)**:
  - `.venv/bin/pytest -q tests/testS1AnalogMac.py` exits `0` (verifies zero-noise 12-bit MAC matches ideal NumPy matmul within `< 3%` RMS error, and verifies droop/mismatch monotonically increase error when uncalibrated).

---

### Unit S1.2 — 1-Hot 4-Pulse Per-Cell PI Trim & Safe Advisory Calibrator
- **Owner**: Worker `glm-5.3` (`--no-tools`) $\to$ Gatekeeper `Neon`.
- **Target Files**: `src/ffAnalogNpu/calib/safeCalibrator.py`, `tests/testS1Calibrator.py`.
- **IN State**: `Unit S1.1` passed (`exit 0`).
- **Internal Logic**:
  1. `OneHotPerCellPiTrim`: Fires 4 sequential 1-hot $+50\,\text{mV}$ calibration rows on `UnipolarMosfetCrossbar4x4`, measures all 16 cells via TIA/ADC, and updates a `4x4` $V_{gate}$ offset LUT with anti-windup clamped PI (`kp, ki`, zero D-term, output clamped to $[2.8, 5.0]\,\text{V}$).
  2. `SafeAdvisoryCalibrator`: Composes copied `sanitizeTelemetryArray()` + `ClampedLlmCalibrator` (`DeterministicRuleOracle` default) with:
     - Minimum telemetry window (`N >= 32`),
     - **Accept-Test** on held-out validation buffer (rejects proposal if accuracy drops `> 1%`),
     - **Last-Known-Good Rollback** snapshot + watchdog timeout fallback to `noop`.
  3. **Hard Prohibitions**: Never read `V_gate` array directly inside `OneHotPerCellPiTrim` (must observe *only* quantized TIA ADC outputs!); never pass `"TN"` or unsanitized keys into `sanitizeTelemetryArray()`.
- **OUT State (Verification Gate)**:
  - `.venv/bin/pytest -q tests/testS1Calibrator.py` exits `0` (verifies 16-cell mismatch trim reduces RMS MAC error below `5%`, blocks adversarial out-of-bound/NaN/PII LLM payloads, and rolls back intentionally toxic proposals).

---

### Unit S1.3 — Stage S1 Drift Co-Simulation & Hardware Spec Gate
- **Owner**: Worker `glm-5.3` (`--no-tools`) $\to$ Gatekeeper `Neon`.
- **Target Files**: `src/ffAnalogNpu/sim/benchmarkS1.py`, `tests/testS1CoSim.py`.
- **IN State**: `Unit S1.2` passed (`exit 0`).
- **Internal Logic**:
  1. Run `FfModelS1` and `FfModelS2` over `UnipolarMosfetCrossbar4x4` + `OneHotPerCellPiTrim` + `SafeAdvisoryCalibrator` across `global_decay` and `subgroup_drift` with $\sigma_{V_{th}}/V_{ov} = 10\%$ and `adcBits in (6, 8, 10, 12)`.
  2. Assert explicit pass/fail hardware gates: `10-bit` ADC + `100 ms` refresh recovers accuracy within $\le 3.0$ percentage points of `Stage S0` digital baseline.
  3. **Hard Prohibitions**: Do not bypass `UnipolarMosfetCrossbar4x4` during forward inference passes.
- **OUT State (Verification Gate)**:
  - `.venv/bin/pytest -q tests/testS1CoSim.py` exits `0` and writes `artifacts/s1SpecGate.json`.

---

### Unit S2.1 — Zero-Writeback Ring-Buffer Activation Streamer
- **Owner**: Worker `glm-5.3` (`--no-tools`) $\to$ Gatekeeper `Neon` (audits `/proc/self/io` check).
- **Target Files**: `src/ffAnalogNpu/runtime/chunkStreamer.py`, `tests/testS2Streamer.py`.
- **IN State**: `Unit S1.3` passed (`exit 0`).
- **Internal Logic**:
  1. Pre-allocate fixed `np.float32` / `np.uint16` ring buffer of shape `(capacity, 4)` slicing incoming `D=16` vectors into `4` row chunks via modular read/write cursors (`head`, `tail`) with zero dynamic file I/O.
  2. **Hard Prohibitions**: Zero `open()`, `tempfile`, `np.save`, `mmap` write, or logging to disk inside the streaming path.
- **OUT State (Verification Gate)**:
  - `.venv/bin/pytest -q tests/testS2Streamer.py` exits `0` (streams `10,000` vectors inside a `chmod 0555` read-only temp dir and verifies `/proc/self/io` `wchar` / `write_bytes` delta `== 0`).

---

### Unit S2.2 — Framed Binary Transport (`USB-CDC` / `SPI` + Loopback Mock `UNO Q`)
- **Owner**: Worker `glm-5.3` (`--no-tools`) $\to$ Gatekeeper `Neon`.
- **Target Files**: `src/ffAnalogNpu/runtime/transport.py`, `tests/testS2Transport.py`.
- **IN State**: `Unit S2.1` passed (`exit 0`).
- **Internal Logic**:
  1. Implement deterministic binary frame codec (`0xA5 | cmd:u8 | seq:u8 | len:u8 | payload | crc8:u8`) supporting commands: `CMD_MAC_4X4`, `CMD_REFRESH_LUT`, `CMD_CAL_4PULSE`, `CMD_OPTICAL_PWM`.
  2. Implement `LoopbackUnoQMock` backed by `UnipolarMosfetCrossbar4x4` + `50 ms` timeout + max `1` retry + CRC corruption rejection.
  3. **Hard Prohibitions**: No unframed raw text parsing; no infinite blocking `read()`.
- **OUT State (Verification Gate)**:
  - `.venv/bin/pytest -q tests/testS2Transport.py` exits `0` (verifies round-trip MAC parity, CRC bit-flip detection + single retry recovery, and deterministic timeout error on dead link).

---

### Unit S2.3 — Behavior Tree Hook & Isolated Two-Timescale Host Runtime
- **Owner**: Worker `glm-5.3` (`--no-tools`) $\to$ Gatekeeper `Neon` (audits subprocess teardown).
- **Target Files**: `src/ffAnalogNpu/runtime/hostLoop.py`, `tests/testS2HostLoop.py`.
- **IN State**: `Unit S2.2` passed (`exit 0`).
- **Internal Logic**:
  1. Implement `BtStatus` enum (`SUCCESS`, `FAILURE`, `SAFE_FALLBACK`) and `FfBehaviorTreeCondition` evaluating goodness margin $m = g_{top1} - g_{top2}$.
  2. Implement `HostRuntime` context manager running the fast `Streamer -> Transport -> FF -> BT` tick in the main process while isolating `SafeAdvisoryCalibrator` in a non-blocking `multiprocessing.Process` (`os.nice(19)` where permitted) communicating over bounded `Queue(maxsize=4)`.
  3. Trip `SAFE_FALLBACK` immediately if transport fails twice consecutively or calibration watchdog expires.
  4. **Hard Prohibitions**: Never block the fast BT tick `queue.get()`; never leave background process alive after `__exit__`.
- **OUT State (Verification Gate)**:
  - `.venv/bin/pytest -q tests/testS2HostLoop.py` exits `0` (verifies `p99 < 20.0 ms` across 500 fast ticks while slow calibrator simulates `200 ms` delay, verifies `SAFE_FALLBACK` on injected link drop, and confirms `0` lingering child processes on exit).
  - Final Full-Suite Gate: `.venv/bin/pytest -q` exits `0` across all `S0 + S1 + S2` tests with zero external OS or sibling-repo dependencies.
