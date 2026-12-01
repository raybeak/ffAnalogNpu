# Software Track Full-Cycle MDMP (`Stage S0`, `Stage S1`, `Stage S2`)

## 0. Software Track Summary (End-to-End Picture)

The software stack in `~/workspace/ffAnalogNpu/` is a **Pure NumPy + Python** architecture (zero heavy framework bloat, `.venv` isolated) structured into three sequential stages:

1. **`Stage S0` — Core FF Engine & BP-Replacement Benchmark (`src/ffAnalogNpu/core/`)**:
   - Implements non-centered `L2-Norm` + `g = mean(h^2)` (`assert g.std() > 0`), deterministic fixed-mask skip routing (`[crop(x_raw), crop(h^{l-1}), h_compute]`), single-pass `CwComp` (`C=4` classes, `4` neurons/class, `D=16`), `SymBa` loss, and continuous depth-normalized dopamine $m_\ell(t) = \frac{\log(\ell+1)}{\log(L+1)} \tilde{M}_t$ ($\ell \in \{1..L\}$).
   - Races `BP` (equal-capacity MLP upper bound), `Mode A` (copied `ffModel.py`), `COA S1` (pure local), `COA S2` (non-negative dopamine gate $\tilde{M}_t \in [0, 1]$), and `COA S3` (signed RPE $\tilde{M}_t \in [-1, 1]$ + Two-Point Antithetic Perturbation) across seeds `[42, 101, 202]`.
2. **`Stage S1` — Analog Physics Twin & Two-Timescale Calibration (`src/ffAnalogNpu/sim/`, `calib/`)**:
   - Simulates the `4x4` single-quadrant unipolar MOSFET crossbar ($V_{DD}=5.0\,\text{V}$, $V_{ref}=2.048\,\text{V}$, $\Delta V_{in} \in [0, +100\,\text{mV}]$, `ALD1106`/`BSS138`, `100 nF` droop, `TMUX1108` $Q_{inj}$, `OPA2340` $V_{os}$/noise, ADC quantization, weight-stationary vs. 16-tile reload latency).
   - Pairs a **Fast Loop** (1-hot 4-pulse per-cell PI trim LUT, anti-windup, no D-term) with a **Slow Loop** (copied `sanitizer.py` + `ClampedLlmCalibrator` wrapped with Accept-Test, Last-Known-Good Rollback, and Watchdog).
3. **`Stage S2` — Host Runtime, Zero-Writeback Streamer & Behavior Tree (`src/ffAnalogNpu/runtime/`)**:
   - Pre-allocated RAM ring-buffer activation streamer (`0 B` disk write-back), framed `USB-CDC`/`SPI` binary protocol (`CRC-8`, `50 ms` timeout, max 1 retry), non-blocking subprocess isolation for the Slow LLM loop, and a Robotics Behavior Tree condition node (`SUCCESS` / `FAILURE` / `SAFE_FALLBACK`).

---

## 1. Mission Analysis (Commander's Intent, Facts, Assumptions, Constraints)

### Commander's Intent (`cmd intent` — Non-Negotiable)
- **KISS & Atomic Changeable**: Small, single-responsibility Pure NumPy modules behind narrow interfaces so any loss, modulator, calibrator, or transport can be swapped or rolled back cleanly.
- **BP-Replacement Validation**: Test `crop(x)+crop(h)` skip wiring and depth-normalized continuous dopamine $m_\ell(t)$ fast on `SyntheticClusterDataset` before expanding task complexity.
- **Self-Contained Vendored Baseline**: Reuse vendored baselines in `src/llmCalibratorSim/` with zero external workspace coupling.
- **Zero-Trust Worker Containment**: Orchestrator is **`Neon`**; code workers are **`pi-shell` (`${PI_CODER_MODEL}` / `${PI_REVIEW_MODEL}`)**. Assume workers can hallucinate APIs, violate specs, or leak context if given broad filesystem/shell access.

### Verified Facts & Logged Tactical Assumptions
- *Fact*: `.venv` has `Python 3.12+`, `numpy`, `pytest`; vendored `src/llmCalibratorSim/` uses `CATEGORIES` (`4`), `EXT_ENUMS` (`doc_slide`, `doc_hwpx`, `doc_md`, `media_img`), `OUTCOMES` (`TP`, `FP`, `FN`), `FEATURE_DIM = 32`.
- *Fact*: `pi-shell` `--tools` is **not** an OS sandbox (`read` can access any user-readable file and send it to the remote model provider).
- *Tactical Assumption A1*: Pure `--no-tools` stdin-to-stdout code generation in `pi-shell` eliminates worker filesystem egress while keeping throughput high when each file is $\le 180$ LOC.
- *Tactical Assumption A2*: For `Stage S0`, projecting `32D` input (`FEATURE_DIM`) via a fixed orthogonal/seeded matrix into `D=16` provides a fair equal-width arena for `BP`, `S1`, `S2`, and `S3`, while retaining `Mode A` (`36 -> 32 -> 16`) as a historical anchor.

---

## 2. Stage-by-Stage COA Development & Comparison

### A. Stage S0 COAs (Core FF Engine Architecture)
`coa;coreApproach;pros;cons;resourceCost;primaryRisk`

- `S0-COA1 (Monolithic Experiment Script)`;`Put BP, S1, S2, S3 in one benchmark script`;`Fast initial draft`;`Violates atomic swappability; hard for untrusted workers to edit without breaking other modes`;`Low`;`Worker regressions across modes`
- `S0-COA2 (Plugin Strategy Pattern — Selected)`;`Separate math primitives (layers.py), common ClassifierProtocol models (models.py), and runner (benchmarkS0.py)`;`Strict atomic boundaries; S1/S2/S3 share exact data/eval harness; <=180 LOC per file`;`Slightly more interface boilerplate`;`Low`;`Interface drift if protocol types are not pinned by Neon first`
- `S0-COA3 (Full Autograd Micro-Engine)`;`Build custom tensor autograd graph in NumPy for arbitrary topologies`;`Generalizes BP to arbitrary graphs`;`Over-engineered bloat; violates KISS`;`High`;`Autograd bugs masking FF vs BP findings`

### B. Stage S1 COAs (Analog Co-Sim & Safe Calibrator)
`coa;coreApproach;pros;cons;resourceCost;primaryRisk`

- `S1-COA1 (Idealized Scalar Noise Wrapper)`;`Add Gaussian noise + uniform quantization to ideal matmul`;`Trivial to code`;`Misses V_th mismatch, RC droop, Q_inj, and 1-hot PI observability`;`Low`;`False confidence before Stage H1 hardware`
- `S1-COA2 (Vectorized 4x4 Physics Twin + Gate-Wrapped Calibrator — Selected)`;`Explicit 4x4 Triode/droop/Q_inj/ADC tile operator + 1-hot 4-pulse PI LUT + Accept-Test/Rollback wrapper around copied ClampedLlmCalibrator`;`Faithful to hardwarePlan.md; reuses copied calibrators.py untouched; runs in milliseconds in NumPy`;`Requires careful unit scaling (Volts/Amps <-> normalized activations)`;`Low-Medium`;`Scale mismatch between normalized FF weights and [2.8, 5.0] V gate window`
- `S1-COA3 (External SPICE / ngspice Co-Sim Loop)`;`Spawn ngspice per forward batch from Python`;`Circuit-exact transient waveforms`;`1000x slower; external binary dependency; stalls CI`;`High`;`Unusable for multi-seed training loops`

### C. Stage S2 COAs (Host Runtime, Streaming & Worker Isolation)
`coa;coreApproach;pros;cons;resourceCost;primaryRisk`

- `S2-COA1 (Threaded Async Loop + Direct Serial)`;`Run BT tick, streamer, and LLM calibrator as Python threads over raw pyserial`;`Simple single process`;`Python GIL / CPU contention can jitter p99 BT latency; hard to test without physical UNO Q`;`Low`;`LLM parse/CPU spike violates p99 < 20 ms gate`
- `S2-COA2 (Pre-Allocated Ring Buffer + Transport Protocol + Multiprocessing Isolation — Selected)`;`Zero-alloc NumPy ring buffer + abstract FramedTransport (LoopbackMockUNO + Serial/SPI) + separate low-priority subprocess Queue for Slow LLM`;`Verifiable 0 B disk write; deterministic HIL loopback in CI without hardware; immune to GIL stalls`;`IPC queue serialization boilerplate`;`Medium`;`Subprocess zombie/leak if shutdown hook is omitted`
- `S2-COA3 (ROS 2 Full Node Graph Now)`;`Implement S2 directly as multiple ROS 2 rclpy nodes`;`Native robotics middleware`;`Heavy build/daemon overhead before PoC core is proven; violates KISS`;`High`;`Middleware debugging overshadowing analog NPU PoC`

### D. Orchestration & Zero-Trust Worker COAs (`Neon` + `pi-shell`)
`coa;coreApproach;pros;cons;resourceCost;primaryRisk`

- `ORCH-COA1 (Scoped Tool Access: pi --tools read,write,edit)`;`Let glm/deepseek read and edit workspace files directly`;`Fewer orchestrator glue steps`;`--tools is NOT an OS sandbox: read can still exfiltrate ~/.ssh or modify wrong files`;`Low`;`Secret egress or unauthorized edits by untrusted model`
- `ORCH-COA2 (Hermetic Zero-Tool Pipe + Neon Gatekeeper — Selected)`;`Neon freezes interface stubs & tests first; pipes ONLY approved context to pi -p --no-tools --no-mcp --no-session; Neon AST-audits output, writes file, and runs pytest`;`Zero filesystem/secret access for glm/deepseek; atomic single-file generation; deterministic rollback`;`Neon writes test gates and extracts code blocks`;`Low-Medium`;`Worker emits markdown chatter around code (mitigated by strict AST/fence extractor)`

---

## 3. Wargame & Red Team Evaluation (`mdmp-redteam` Format)

`finding;severity;attackOrFailureVector;mitigation;status`

- `RT-SW1 (Untrusted Worker Secret Egress / Rogue Imports)`;`CRITICAL`;`pi-shell` with `read` tool can read user home files and transmit to an external provider, or worker may emit `subprocess`/`urllib`/`os.system` payloads that execute during `pytest`;`Enforce ORCH-COA2 (--no-tools --no-mcp --no-session --no-extensions --no-skills --no-context-files); Neon runs an AST import/call allowlist check BEFORE executing pytest`;`MITIGATED IN OPORD`
- `RT-SW2 (Normalized Weight <-> Physical Gate Voltage Mapping Gap)`;`HIGH`;FF weights $W \in \mathbb{R}$ in `Stage S0` have arbitrary scale, whereas `Stage S1` `4x4` crossbar requires $V_{gate} \in [2.8, 5.0]\,\text{V}$ + Option B digital offset subtraction;`Define explicit affine quantizer/mapper W_shadow -> (V_gate_pos, W_offset_col) with clipping diagnostics in Unit S1.1`;`MITIGATED IN OPORD`
- `RT-SW3 (Worker Hallucinating Signatures Across Units)`;`HIGH`;`glm`/`deepseek` inventing different method names or tensor shapes between `layers.py`, `models.py`, and `analogMac.py`;`Neon authors canonical Python type/protocol header (types.py) FIRST and injects it verbatim into every worker prompt`;`MITIGATED IN OPORD`
- `RT-SW4 (Accept-Test Data Snooping / Thrashing)`;`MEDIUM`;If `SafeAdvisoryCalibrator` accept-tests on tiny noisy batches (e.g., $N < 16$), random fluctuation triggers false rollbacks or accepts bad params;`Require minimum window N >= 32 records + cooldown steps between LLM proposals + deterministic hysteresis margin`;`MITIGATED IN OPORD`
- `RT-SW5 (Subprocess Leak in Stage S2 Tests)`;`MEDIUM`;Isolated calibrator worker process left alive if `pytest` fails mid-run;`Enforce context-manager (`with HostRuntime():`) + `atexit`/timeout `terminate()->kill()` verified in test teardown`;`MITIGATED IN OPORD`

---

## 4. Final COA Recommendation & Verdict

- **Selected Architecture**: **`S0-COA2` + `S1-COA2` + `S2-COA2` + `ORCH-COA2` (Hermetic Zero-Tool `pi-shell` Workers + `Neon` AST/Gatekeeper)**.
- **Model Assignment inside `ORCH-COA2`**:
  - **`Neon` (Orchestrator & Gatekeeper)**: Owns `types.py` contracts, test suites (`tests/test*.py`), AST security scanner, file writes, `pytest` gate execution, and Git commits.
  - **`pi-shell` (`${PI_CODER_MODEL}`)**: Generates bounded single-module implementation bodies (`<= 85 LOC`) under `--no-tools`.
  - **`pi-shell` (`${PI_REVIEW_MODEL}`)**: Optional secondary `--no-tools` code reviewer / diff checker on generated pure-Python snippets (zero repo read access).
- **Verdict**: **`GO` for OPORD Execution** (documented in `doc/swOpord.md`).
