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

## Quickstart (Straight Out of Git)

```bash
git clone <repo-url> ffAnalogNpu
cd ffAnalogNpu
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Run full automated test suite
pytest -q

# Run Stage S0 3-seed benchmark (BP vs ModeA vs S1 vs S2 vs S3)
python -m ffAnalogNpu.core.benchmarkS0

# Run interactive or CLI depth probe (L, best-epoch, clip)
python -m ffAnalogNpu.core.depthProbe -L 128 --best-epoch --clip
```

*(Optional live LLM calibration: copy `.env.example` to `.env` or export `LLM_API_BASE_URL` / `LLM_API_KEY` / `LLM_MODEL`. Default benchmarks and tests run 100% offline with zero keys.)*

---

## Entry Points (Human & AI Agent Reference)

- **Interactive / CLI Depth Probe**: `python -m ffAnalogNpu.core.depthProbe` (prompts for `L`, `best-epoch`, `clip` when flags are omitted; supports `-L <int>`, `--best-epoch` / `--no-best-epoch`, `--clip` / `--no-clip`, `--epochs <int>`).
- **Stage S0 Benchmark**: `python -m ffAnalogNpu.core.benchmarkS0` — writes `artifacts/s0Benchmark.json`.
- **Stage S1 Analog Co-Sim**: `python -m ffAnalogNpu.sim.benchmarkS1` — writes `artifacts/s1SpecGate.json`.
- **Verification Gate**: `pytest -q` — must pass before any commit or stage transition.
- **Agent Contracts**: `src/ffAnalogNpu/types.py` (frozen constants & `ClassifierProtocol` / `MacBackendProtocol`) and `doc/swOpord.md` (atomic unit specs & AST gate).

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

- **Timestamp**: `2026-12-01T14:26:16+09:00`
- **Config**: `L=64` | `bestEpoch=True` | `clip=True` | `dataset=cluster` | `analog (adc=10b, vth=0.1)` | `crop=4/4/8` | `seed=42`

| Model | Best Acc | Final Acc | Final Min Rank | Elapsed |
| :--- | ---: | ---: | ---: | ---: |
| `BP` | `0.2583 (ep 1)` | `0.2583` | `0.000` | `58473.81 ms` |
| `S1_cropOff` | `0.9750 (ep 4)` | `0.9750` | `1.301` | `57380.90 ms` |
| `S1_cropOn` | `0.9667 (ep 3)` | `0.9500` | `6.079` | `28416.10 ms` |
| `S2_dopamine` | `0.9500 (ep 4)` | `0.9500` | `8.959` | `32326.36 ms` |
| `S3_perturb` | `0.8083 (ep 7)` | `0.6917` | `5.911` | `66068.65 ms` |
<!-- LATEST_PROBE_END -->
