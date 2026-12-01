# Software Track Plan (`ffAnalogNpu`)

All constants (`D = 16`, `C = 4`, seeds `[42, 101, 202]`, `SyntheticClusterDataset`) follow the Canonical Spec in `README.md`.

---

## 1. Goal & Atomic Module Boundaries

Build a clean, copy-reused **Pure NumPy + Python** stack (zero heavy framework bloat; full MDMP in `doc/swFullMdmp.md`, atomic execution order in `doc/swOpord.md`) where each block is independently swappable:
- `src/ffAnalogNpu/types.py` — Canonical frozen configs & protocols authored by `Neon` (`Unit S0.0`).
- `src/ffAnalogNpu/core/{layers.py,models.py,benchmarkS0.py}` — FF primitives, swappable modes (`S1`, `S2`, `S3`) + `BP` baseline (`Units S0.1–S0.3`).
- `src/ffAnalogNpu/sim/{analogMac.py,benchmarkS1.py}` — Physics twin of the unipolar `4x4` MOSFET crossbar, `100 nF` droop, `TMUX1108` $Q_{inj}$, `OPA2340` $V_{os}$/noise, and ADC quantization (`Units S1.1, S1.3`).
- `src/ffAnalogNpu/calib/safeCalibrator.py` — 1-hot 4-pulse per-cell PI trim LUT + copied `sanitizer.py`/`ClampedLlmCalibrator` wrapped with **Accept-Test + Rollback + Watchdog** (`Unit S1.2`).
- `src/ffAnalogNpu/runtime/{chunkStreamer.py,transport.py,hostLoop.py}` — Zero-writeback ring-buffer streamer, framed `USB-CDC`/`SPI` packet transport, and isolated Behavior Tree loop (`Units S2.1–S2.3`).

---

## 2. Algorithmic Spec (No Contradictions)

### Goodness & Normalization (Fixes Centered LayerNorm Collapse)
- **Normalization**: Non-centered **L2 / RMS normalization** across the feature dimension (`axis=-1`): $\hat{x} = \frac{x}{\|x\|_2 + \epsilon}$ (matching copied `ffModel.py`; centered `LayerNorm` + raw mean is explicitly prohibited because mean $\equiv 0$).
- **Goodness**: Mean-of-squares per group/layer: $g = \frac{1}{N} \sum_{i=1}^{N} h_i^2$ after ReLU ($h \ge 0$). Mandatory unit test: `assert g.std() > 0` on non-trivial batches.

### Swappable Learning Modes
- **Mode A (Baseline — vendored `src/llmCalibratorSim/ffModel.py`)**: Label-clamped Positive + Hard-Negative updates (`train = 2 passes`, `infer = C passes`), `GroupParams` ($\theta, \alpha, \beta, T$). Used as regression baseline.
- **Mode B (`CwComp + SymBa` — Primary PoC)**:
  - Layer output `[B, 16]` is partitioned into `C = 4` disjoint class groups of `4` neurons each: $g_c = \frac{1}{4}\sum_{i \in G_c} h_i^2$.
  - **Inference**: **1 forward pass** ($\hat{y} = \arg\max_c g_c$).
  - **Training**: Positive group $g_{pos} = g_{y}$ vs. competing negative groups $g_{neg} = \max_{c \neq y} g_c$ (or mean over $c \neq y$), optimized with symmetric loss $L = \log(1 + \exp(\alpha (g_{neg} - g_{pos})))$. No fixed threshold $\theta$ required for classification; optional confidence gate uses margin $m = g_{top1} - g_{top2}$.
- **Channel Split (`crop + concat`, Optional Atomic Flag)**: Fixed-mask subsampling (`[crop(x_raw), crop(h^{l-1}), compute] -> [B, 16]`) to preserve raw input detail and Effective Rank with zero analog adders (`crop on/off` ablation in S0).
- **Continuous Depth-Normalized Dopamine ($m_\ell(t)$)**:
  - Layer index $\ell \in \{1, \dots, L\}$ (1-indexed so layer 1 never zeroes out): $m_\ell(t) = \frac{\log(\ell + 1)}{\log(L + 1)} \cdot \tilde{M}_t$.
  - *Mode S2 (Hybrid Gate)*: Non-negative global surprise $\tilde{M}_t = \text{clip}(1 - R_t, 0, 1) \in [0, 1]$ scales `SymBa` updates (zero Double-Negative sign flip).
  - *Mode S3 (Task-Agnostic Research)*: Signed continuous RPE $\tilde{M}_t = \tanh((R_t - \bar{R}_t)/(\sigma_R + \epsilon)) \in [-1, 1]$ paired with **Two-Point Antithetic Perturbation** ($R(h+\xi) - R(h-\xi)$).

### Advisory-Only LLM Safety Contract
- **Telemetry Schema**: `("TP", "FP", "FN")` outcomes (matching copied `sanitizer.py`, where 4-class rejection is logged as `FN`) + `raw_goodness_G` + `ext_enum` + `timestamp_s`, passed through `sanitizeTelemetryArray()` (0 bytes PII/raw embeddings).
- **Guardrails**:
  1. `clampAndValidateOutput()` enforces hard step bounds (`DELTA_BOUNDS` from `calibrators.py`, e.g., $|\Delta \theta| \le 0.15$, $|\Delta \alpha| \le 0.20$).
  2. **Accept-Test**: Proposed update is evaluated on a held-out recent telemetry window; applied only if balanced accuracy / ECE does not regress beyond tolerance ($\le 1\%$).
  3. **Rollback & Watchdog**: Last-known-good parameter snapshot retained; timeout/parse error/regression reverts immediately to safe baseline (`noop` + local PI trim).

---

## 3. Staged Software Roadmap & Quantitative Exit Gates

### Stage S0: Copy-Reuse Baseline & BP Benchmark (`src/ffAnalogNpu/core/`, `tests/`)
- Use the vendored baseline modules (`ffModel.py`, `calibrators.py`, `sanitizer.py`, `driftEnv.py`, `stressTrajectory.py`) under `src/llmCalibratorSim/` without modifying them.
- Benchmark on `SyntheticClusterDataset` (seeds `[42, 101, 202]`, 2-layer `D=16`, `C=4`):
  - `BP (2-layer MLP)` vs. `Mode A (copied FF)` vs. `Mode B (CwComp + SymBa)` vs. `Mode B + Channel Split`.
  - Record Pi/Host CPU latency and MAC count as digital baseline.
- **Exit Gate**:
  - `Mode B` 3-seed mean single-pass accuracy $\ge 90\%$ of `BP` baseline (relative), with 95% CI lower bound $\ge 85\%$.
  - Effective Rank (exponential Shannon entropy of singular values of hidden covariance) $\ge 0.5 D$ (`>= 8.0`) on all hidden layers.
  - All copied + new `pytest` tests exit `0`, including `assert g.std() > 0` and sanitizer/clamp adversarial tests.

### Stage S1: Analog Non-Ideality Co-Simulation (`src/ffAnalogNpu/sim/`)
- Implement `PhysicsMosfetTwin` for the `4x4` unipolar crossbar ($V_{DD}=5.0\,\text{V}$, $V_{ref}=2.048\,\text{V}$, $\Delta V_{in} \in [0, 100\,\text{mV}]$, `ALD1106`/`BSS138` Triode model):
  - Include $\sigma_{V_{th}} / V_{ov} \in \{0\%, 5\%, 10\%\}$, `100 nF` RC droop, `TMUX1108` $Q_{inj}$, `OPA2340` $V_{os}$ + thermal noise floor, ADC quantization sweep (`6, 8, 10, 12 bit`), and `4x4` tiling latency model (16 tile reloads for $D=16$ vs. weight-stationary single tile).
- Simulate 1-hot 4-pulse per-cell PI trim + Clamped Advisory LLM (with `DeterministicRuleOracle` in CI).
- **Exit Gate**:
  - Under $\sigma_{V_{th}} / V_{ov} = 10\%$ + `global_decay`/`subgroup_drift`, calibrated accuracy recovers within $\le 3$ percentage points (absolute) of ideal Stage S0 Mode B baseline.
  - Documented pass/fail hardware specs: minimum ADC bits (target $\le 10$-bit), max $T_{refresh}$, and tile-reload latency budget.

### Stage S2: Host Runtime, Activation Streamer & BT Hook (`src/ffAnalogNpu/runtime/`)
- **Activation Streamer**: RAM ring-buffer streaming quantized input activations to `Arduino UNO Q` (`USB-CDC` framed packets with CRC-8; weights resident on crossbar or tiled per budget).
- **Front-End**: Pluggable interface (`SyntheticClusterDataset` -> frozen `EmbeddingGemma 2` with linear projection to `D = 16`, subject to Pi RAM budget check).
- **Process Isolation**: Async LLM runs in a separate low-priority process (`nice -n 19`, memory cap); never runs on the BT tick thread.
- **Behavior Tree Hook**: Exposes `SUCCESS` / `FAILURE` / `SAFE_FALLBACK` (triggered if calibration watchdog trips).
- **Exit Gate**:
  - `write_bytes == 0` verified via `/proc/<pid>/io` (and read-only directory test) during 5-minute continuous streaming loop.
  - Fast BT tick latency `p99 < 20 ms` while async LLM process runs under load.
