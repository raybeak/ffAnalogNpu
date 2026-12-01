# ffAnalogNpu

**Language**: English | [한국어 (README.ko.md)](README.ko.md)

Unified, KISS, atomic-swappable PoC combining a **Forward-Forward (FF) Decision Core** with a **4x4 MOSFET Analog MAC Accelerator** and **Two-Timescale Calibration (Local Per-Cell PI Trim + Clamped Advisory LLM)** for edge robotics.

---

## Commander's Intent & Design Principles

- **KISS & Atomic Changeable**: Every block (FF loss/norm, calibration controller, analog backend, transport link) sits behind a narrow interface so individual pieces can be swapped or rolled back without rewriting the stack.
- **Honest Hardware Scope**: In this PoC, the `4x4` analog crossbar is a **forward MAC accelerator**; training updates are tracked in Digital Shadow RAM and written back to analog Gate Capacitors during refresh. Pi CPU/NumPy latency and energy baselines are tracked alongside analog results.
- **Self-Contained & Standalone**: Zero OS-specific shell hooks, zero external repo dependencies, pure Python + NumPy (`pip install -e ".[dev]"` works straight out of `git clone`).
- **Explicit Non-Goals**: `MeMo` framework, `PFF`, `CaFo` random fixed kernels.

---

## RTG Reproduction Guide (Every Environment)

Follow these atomic steps on any Linux, macOS, or Windows environment to verify both offline PoC benchmarks and live AI meta-calibration.

### Step 0 — Prerequisites
- **Python `3.11+`** (`3.12` tested) and `git`
- **Pure NumPy + stdlib only** — zero GPU, CUDA, or PyTorch dependency required

### Step 1 — Clone & Isolated Environment

**Linux / macOS (`bash` / `zsh`)**:
```bash
git clone https://github.com/raybeak/ffAnalogNpu.git
cd ffAnalogNpu
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

**Windows (`PowerShell`)**:
```powershell
git clone https://github.com/raybeak/ffAnalogNpu.git
cd ffAnalogNpu
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

### Step 2 — Offline Verification Gate (Zero API Key)
All core benchmarks and tests run 100% offline with zero external credentials:
```bash
pytest -q
python -m ffAnalogNpu.core.benchmarkS0
python -m ffAnalogNpu.core.stressBench
python -m ffAnalogNpu.sim.analogTrain
python -m ffAnalogNpu.calib.liveEval --backend oracle --cycles 14
```

### Step 3 — Live AI Meta-Calibrator (Your Own API)
Use [.env.example](.env.example) as your environment template. Never commit real keys or pass API keys as CLI flags.

#### 3a. Local OpenAI-Compatible Server (Ollama / vLLM / LM Studio)
- **Linux / macOS**:
  ```bash
  LLM_API_BASE_URL="http://127.0.0.1:11434/v1" LLM_MODEL="qwen2.5:7b" \
    python -m ffAnalogNpu.calib.liveEval --backend openai --cycles 14 --timeout 30
  ```
- **Windows (`PowerShell`)**:
  ```powershell
  $env:LLM_API_BASE_URL="http://127.0.0.1:11434/v1"; $env:LLM_MODEL="qwen2.5:7b"
  python -m ffAnalogNpu.calib.liveEval --backend openai --cycles 14 --timeout 30
  ```

#### 3b. Hosted OpenAI-Compatible API (OpenAI / OpenRouter / Custom Gateway)
- **Linux / macOS**:
  ```bash
  export LLM_API_BASE_URL="https://api.openai.com/v1"
  export LLM_API_KEY="<your-api-key>"
  export LLM_MODEL="gpt-4o-mini"
  python -m ffAnalogNpu.calib.liveEval --backend openai --cycles 14 --timeout 30
  ```
- **Windows (`PowerShell`)**:
  ```powershell
  $env:LLM_API_BASE_URL="https://api.openai.com/v1"
  $env:LLM_API_KEY="<your-api-key>"
  $env:LLM_MODEL="gpt-4o-mini"
  python -m ffAnalogNpu.calib.liveEval --backend openai --cycles 14 --timeout 30
  ```
- CLI overrides are also supported directly: `--base-url <url> --model <id> --timeout <sec> --out <path>`.

#### 3c. Optional Pi CLI (`--backend pi`)
```bash
python -m ffAnalogNpu.calib.liveEval --backend pi --model "<provider/model>" --thinking off --cycles 14 --timeout 30
```
*(Keep `--thinking off` for reasoning-capable models to avoid hidden CoT latency or output-token exhaustion.)*

### Step 4 — Reading the Output JSON
- `parseSuccessRate` — Fraction of calibration windows yielding valid clamped JSON (`1.0` expected for healthy endpoints).
- `rollbackCount` — Number of proposals rejected by the offline `SafeAdvisoryCalibrator` accept-test gate.
- `watchdogTripped` — `false` expected; trips to `true` after consecutive parse/sanitizer/regression faults and engages safe local PID fallback.
- `p99CallMs` — 99th-percentile wall-clock latency per backend call in milliseconds.
- `errorCount` / `lastError` — Secret-free exception counter and last diagnostic error string (empty `""` on clean runs).

---

## Entry Points (Human & AI Agent Reference)

- **Interactive / CLI Depth Probe**: `python -m ffAnalogNpu.core.depthProbe` (prompts for `L`, `best-epoch`, `clip` when flags are omitted; supports `-L <int>`, `--best-epoch` / `--no-best-epoch`, `--clip` / `--no-clip`, `--dataset {cluster,spiral,drift}`, `--analog`, `--raw-crop`, `--prev-crop`, `--epochs <int>`).
- **Stage S0 Benchmark**: `python -m ffAnalogNpu.core.benchmarkS0` — writes `artifacts/s0Benchmark.json`.
- **Stage S1 Analog Co-Sim**: `python -m ffAnalogNpu.sim.benchmarkS1` — writes `artifacts/s1SpecGate.json`.
- **Nonlinear Spiral & Regression Stress Bench**: `python -m ffAnalogNpu.core.stressBench` — writes `artifacts/b2StressBench.json`.
- **True Analog-in-the-Loop Training**: `python -m ffAnalogNpu.sim.analogTrain` — writes `artifacts/b3AnalogTrain.json`.
- **Live-Ready Meta-Calibrator Eval**: `python -m ffAnalogNpu.calib.liveEval --backend {oracle,flaky_mock,openai,pi}` — writes `artifacts/c2LiveCalibReport.json` (or `--out <path>`).
- **Verification Gate**: `pytest -q` — must pass before any commit or stage transition.
- **Agent Contracts**: `src/ffAnalogNpu/types.py` (frozen constants & `ClassifierProtocol` / `MacBackendProtocol`), `doc/swOpord.md` (Stage S0–S2 OPORD), and `doc/swPhase2Opord.md` (Phase 2 OPORD).

---

## Model Variants & Why They Are Designed This Way

- **`BP` (`BpMlpBaseline`)**: Standard Backpropagation MLP (`D=16`, ReLU, Cross-Entropy).
  - *Why*: Digital reference baseline; demonstrates why global backward weight-transport degrades on deep or mismatched analog crossbars (forward-backward weight mismatch, vanishing gradients, and hidden rank collapse across $L=16\text{–}64$).
- **`S1_cropOff` (`FfModelS1`, `useCropSkip=False`)**: Backpropagation-free Forward-Forward using L2 normalization, **Class-wise Competitive Goodness (`CwComp`)** (`4` neurons/class), and **Symmetric Balanced Loss (`SymBa`)** ($\log(1 + e^{-\alpha(g_{\text{pos}} - g_{\text{neg}})}) $).
  - *Why*: Removes backward weight-transport and synthetic negative passes (single forward pass per input) so inference and local updates map directly onto unipolar analog MAC tiles; serves as the ablation control exposing rank decay without skip routing.
- **`S1_cropOn` (`FfModelS1`, `useCropSkip=True`)**: `S1` plus **Fixed-Mask Crop Skip**, reserving fixed channel slices for raw input (`rawCrop`) and previous hidden state (`prevCrop`) while allocating `computeDim = D - rawCrop - prevCrop` to new ReLU features (e.g., `2/2/12` or `4/4/8`).
  - *Why*: Prevents deep rank collapse across $L=16\text{–}64$ layers and preserves raw input geometry using pure wire/index routing—requiring zero extra analog MACs or residual-adder hardware.
- **`S2_dopamine` (`FfModelS2`)**: `S1_cropOn` modulated per layer $\ell \in [1, L]$ by a non-negative global reward-error dopamine gate $m_\ell(t) = \frac{\log(\ell+1)}{\log(L+1)} \cdot \text{clip}(1 - \bar{R}_t,\, 0.05,\, 1.0)$ ($\bar{R}_t$ = EMA reward).
  - *Why*: Non-negative gating avoids double-negative reverse learning with `SymBa`, throttles redundant weight writes when accuracy is already high (reducing analog capacitor refresh and NVM wear), and depth-$\log$ scaling stabilizes shallow layers while letting deeper layers adapt faster.
- **`S3_perturb` (`FfModelS3`)**: Backpropagation-free **Two-Point Antithetic Perturbation** (node-perturbation ES with $\pm\xi$, $\sigma_\xi = 0.08$, plus Fixed-Mask Crop Skip).
  - *Why*: Drops `CwComp` class-label coupling so the same forward-only hardware can optimize arbitrary scalar objectives (continuous regression, RL rewards), trading $2\times$ forward evaluations and higher variance for task-agnostic learning.

---

## Atomic Module Map (`IN -> Logic -> OUT`)

- **`core/benchmarkS0.py`**: `SyntheticClusterDataset` (3 seeds `[42, 101, 202]`, $L \in \{2, 4\}$) $\rightarrow$ trains/evaluates `BP`, `ModeA_copied`, `S1_cropOff`, `S1_cropOn`, `S2_dopamine`, `S3_perturb` + `effectiveRank` $\rightarrow$ `artifacts/s0Benchmark.json`.
- **`core/depthProbe.py`**: CLI/interactive specs (`L`, `dataset`, `analog`, `crop`, `clip`, `bestEpoch`) $\rightarrow$ deep-layer + optional `4x4` analog inference sweep (`readmeUpdater.py`) $\rightarrow$ JSON stdout + `README.md` `LATEST_PROBE` table.
- **`core/stressBench.py`**: 3-seed 4-arm `spiral` ($L=4$) + continuous 16D `sin` regression ($L=2$) $\rightarrow$ stress-tests nonlinear boundaries and task-agnostic `S3` MSE reduction $\rightarrow$ `artifacts/b2StressBench.json`.
- **`sim/analogMac.py` & `sim/benchmarkS1.py`**: Trained `S1`/`S2` weights, `adcSweep=(6, 8, 10, 12)`, $\sigma_{Vth}=0.10$ $\rightarrow$ vectorized `4x4` unipolar MOSFET crossbar twin (`matmulTiledFast`) + 1-hot 4-pulse per-cell PI trim (`OneHotPerCellPiTrim`) + `SafeAdvisoryCalibrator` gate check $\rightarrow$ `artifacts/s1SpecGate.json`.
- **`sim/analogTrain.py`**: $\sigma_{Vth} \in \{0.10, 0.15\}$, `adcBits=10`, `usePiTrim=True` $\rightarrow$ True Analog-in-the-Loop training with ADC quantization + capacitor droop comparing `BP_mismatched` vs `S1_cropOn` vs `S2_dopamine` $\rightarrow$ `artifacts/b3AnalogTrain.json`.
- **`calib/safeCalibrator.py` & `calib/liveEval.py`**: 14-cycle `compound_shock` stream + `{oracle, flaky_mock, openai, pi}` $\rightarrow$ 8-key zero-PII sanitizer $\rightarrow$ LLM/oracle JSON proposal $\rightarrow$ `DELTA_BOUNDS` hard clamp $\rightarrow$ offline accept-test/rollback + watchdog PID fallback $\rightarrow$ `artifacts/c2LiveCalibReport.json` (or `--out`).
- **`runtime/{chunkStreamer.py, transport.py, hostLoop.py}`**: Activation chunks + calibration commands $\rightarrow$ zero-writeback RAM ring buffer (`ChunkStreamer`) + CRC-8 framed USB-CDC/SPI loopback (`LoopbackUnoQTransport`) + process-isolated Behavior Tree (`p99 < 20 ms`, `SAFE_FALLBACK`) $\rightarrow$ verified by `tests/testS2*.py`.

---

## Canonical Spec (Single Source of Truth)

All 3 plan documents reference these locked PoC constants:

- **Task & Classes**: `C = 4` classes (`cat_0..cat_3`), `4` extension/sensor groups (`doc_slide`, `doc_hwpx`, `doc_md`, `media_img`), `FEATURE_DIM = 32`, `SyntheticClusterDataset` (3 drift scenarios: `global_decay`, `subgroup_drift`, `structural_label_swap`) with fixed seeds `[42, 101, 202]`.
- **Logical Width**: `D = 16` neurons per hidden layer (`4` neurons/class under `CwComp`, satisfying $\ge 4$ neurons/class; Mode A baseline uses `32 -> 16`, Mode B uses `16 -> 16` after front-end projection).
- **Physical Crossbar**: `4x4` single-quadrant unipolar N-MOSFET array (`16` cells, `4` TIA channels, Option B digital offset subtraction for signed weights).
- **Analog Rail & Reference**: $V_{DD,\text{analog}} = 5.0\,\text{V}$, independent precision reference $V_{ref} = 2.048\,\text{V}$ (`REF3020` + unity buffer), strictly non-negative Drain swing $\Delta V_{in} \in [0, +100\,\text{mV}]$ so $V_{DS} \ge 0$ always.
- **Truth Sources**:
  - `Digital Shadow Weights (RAM)` = source of truth for weight updates and refresh targets.
  - `Analog Gate Capacitors (100 nF C0G/film)` = source of truth for physical forward MAC execution.
- **Transport Link**: `USB-CDC` (115200/921600 baud framed binary packets with CRC-8, timeout `50 ms`, max 1 retry) for H2–H3 bring-up; swappable to `SPI` behind the same transport interface.

---

## Directory Structure

- `README.md` — Master spec, boundaries, and copy-only reuse map.
- `softwarePlan.md` — Software track (`Stage S0`–`S2`): FF core, analog co-sim, host runtime, clamped LLM calibrator.
- `hardwarePlan.md` — Hardware track (`Stage H0`–`H3`): single-quadrant `4x4` MOSFET crossbar, TIA, `Arduino UNO Q` firmware, HIL tests.
- `doc/swCoaMdmp.md` — Software track MDMP COAs (`S1 / S2 / S3`) with `Why (cmd intent)` rationale.
- `doc/hwCoaMdmp.md` — Hardware track MDMP COAs (`H1 / H2 / H3`) with `Why (cmd intent)` rationale.
- `doc/swFullMdmp.md` — Full-cycle software MDMP across `Stage S0`, `S1`, `S2`, and Zero-Trust worker isolation.
- `doc/swOpord.md` — Atomic OPORD (`Unit S0.0`–`S2.3`) for `Neon` orchestrator + `--no-tools` `pi-shell` (`glm`/`deepseek`) workers.
- `.gitignore` — Excludes secrets (`.env*`), cache, binaries; allows curated benchmark reports in `artifacts/` when explicitly tracked.

---

## Vendored Baseline (`src/llmCalibratorSim/`)

The repository vendors a self-contained pure-NumPy baseline under `src/llmCalibratorSim/` so all benchmarks, drift scenarios, and sovereignty-safe calibration tests run offline with zero external workspace coupling:
- `ffModel.py` — L2-norm + `mean(h^2)` baseline (`Mode A`), `GroupParams`, `replayUpdate`.
- `calibrators.py` — `ClampedLlmCalibrator`, `DELTA_BOUNDS`, `GlobalPidCalibrator`, `PerGroupPidCalibrator`, `DeterministicRuleOracle`, `OpenAiCompatibleBackend`, `PiCliBackend`.
- `sanitizer.py` — Strict 8-key zero-PII JSON telemetry sanitizer.
- `driftEnv.py` & `stressTrajectory.py` — 3-scenario drift benchmark (`global_decay`, `subgroup_drift`, `structural_label_swap`) + `ActivityGatedFeedback`.
- Inherited hardware lessons: external `100 nF` C0G/film gate caps (`Delta V_inj << 1 LSB`); `TP/FP/FN` + `raw_goodness_G` telemetry with hard step clamping; low-$V_{th}$ MOSFETs (`ALD1106` / binned `BSS138`, never `2N7000`).

---

## System Architecture

```mermaid
flowchart TD
    subgraph SW["Software Track (Raspberry Pi / Host)"]
        RAW["Sensors / Files"] --> EG["Frozen Front-End (Synthetic -> EmbeddingGemma 2)"]
        EG --> STREAM["RAM Ring-Buffer Activation Streamer (0 B SSD Write)"]
        SHADOW["Digital Shadow Weights (Train Truth, D=16 -> 4x4 Tiles)"]
        LOG["Confusion Telemetry (TP/FP/FN + G)"] --> SAN["Sanitizer (Zero PII)"]
        SAN --> LLM["Advisory LLM Meta-Calibrator (Slow Loop)"]
        LLM --> GATE["Hard Clamp + Accept-Test + Rollback Gate"]
        GATE -->|Approved Params / Tactics| SHADOW
        BT["Robotics Behavior Tree (Fail-Safe on Cal Fault)"]
    end

    subgraph HW["Hardware Track (Arduino UNO Q + 4x4 Analog MAC)"]
        UNO["Arduino UNO Q (1-Hot Cal-Pulse PI Trim, Mux Refresh, SPI DAC/ADC)"]
        DAC["4-ch 12-bit SPI DAC (Row V_in 0..100 mV) + Refresh DAC + TMUX1108"]
        XBAR["4x4 Low-Vth MOSFET Crossbar (V_DS >= 0, 100 nF Gate Caps)"]
        TIA["4x Source-Side TIA (V_ref = 2.048 V, OPA2340/OPA4320)"]
        ADC["ADC Readout (0.2..2.048 V)"]
        UNO --> DAC --> XBAR --> TIA --> ADC --> UNO
    end

    STREAM <-->|Framed USB-CDC / SPI| UNO
    SHADOW -->|Refresh / Tile Write| UNO
    UNO -->|Tile MAC Sum -> Host ReLU/Norm| BT
    BT --> LOG
```

<!-- LATEST_PROBE_START -->
---

## Latest Entrypoint Result

- **Timestamp**: `2026-12-01T16:58:20+09:00`
- **Config**: `L=16` | `bestEpoch=True` | `clip=True` | `dataset=cluster` | `analog (adc=10b, vth=0.1)` | `crop=2/2/12` | `seed=42`

| Model | Best Acc | Final Acc | Final Min Rank | Elapsed |
| :--- | ---: | ---: | ---: | ---: |
| `BP` | `0.8167 (ep 5)` | `0.7583` | `2.246` | `15392.37 ms` |
| `S1_cropOff` | `0.9750 (ep 4)` | `0.9750` | `3.965` | `13840.25 ms` |
| `S1_cropOn` | `0.9750 (ep 4)` | `0.9750` | `5.166` | `13445.99 ms` |
| `S2_dopamine` | `0.9417 (ep 4)` | `0.9250` | `8.967` | `15135.54 ms` |
| `S3_perturb` | `0.7167 (ep 7)` | `0.6167` | `4.186` | `30256.81 ms` |
<!-- LATEST_PROBE_END -->
