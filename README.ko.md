# ffAnalogNpu

**Language**: [English (README.md)](README.md) | 한국어

Edge Robotics를 위한 **Backpropagation-free Forward-Forward (FF) Decision Core**, **4x4 MOSFET Analog MAC Accelerator**, **Two-Timescale Calibration (로컬 셀별 PI Trim + Clamped Advisory LLM)** 을 결합한 통합 PoC 저장소입니다.

---

## Commander's Intent & 설계 원칙

- **KISS & Atomic Changeable**: 모든 핵심 블록(FF Loss/Norm, Calibration Controller, Analog Backend, Transport Link)을 좁은 인터페이스 뒤에 배치해 전체 스택 재작성 없이 개별 교체가 가능합니다.
- **현실적 Hardware 범위**: 본 PoC에서 `4x4` Analog Crossbar는 **Forward MAC Accelerator** 역할을 담당하며, 학습 가중치 업데이트는 Digital Shadow RAM에서 추적한 뒤 Refresh 주기에 맞춰 Analog Gate Capacitor에 반영합니다.
- **Self-Contained & Standalone**: OS 종속 셸 훅이나 외부 저장소 의존성 없이 Pure Python + NumPy만으로 `git clone` 직후 `pip install -e ".[dev]"`로 바로 실행됩니다.
- **Explicit Non-Goals**: `MeMo` Framework, `PFF`, `CaFo` random fixed kernels.

---

## Quickstart (Clone 직후 바로 실행)

```bash
git clone <repo-url> ffAnalogNpu
cd ffAnalogNpu
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# 전체 자동화 테스트 스위트 실행
pytest -q

# Stage S0 3-seed 벤치마크 실행 (BP vs ModeA vs S1 vs S2 vs S3)
python -m ffAnalogNpu.core.benchmarkS0

# 대화형 또는 CLI Depth Probe 실행 (L, best-epoch, clip)
python -m ffAnalogNpu.core.depthProbe -L 128 --best-epoch --clip
```

*(선택적 실시간 LLM Calibration: `.env.example`을 `.env`로 복사하거나 `LLM_API_BASE_URL` / `LLM_API_KEY` / `LLM_MODEL` 환경변수를 설정하세요. 기본 벤치마크와 테스트는 API 키 없이 100% 오프라인으로 동작합니다.)*

---

## 진입점 (Human & AI Agent Reference)

- **대화형 / CLI Depth Probe**: `python -m ffAnalogNpu.core.depthProbe` (플래그 생략 시 `L`, `best-epoch`, `clip` 등을 순차 입력; `-L <int>`, `--best-epoch` / `--no-best-epoch`, `--clip` / `--no-clip`, `--dataset {cluster,spiral,drift}`, `--analog`, `--raw-crop`, `--prev-crop`, `--epochs` 지원; 실행 시 [README.md](README.md) 말미 타임스탬프 결과 자동 갱신, `--no-update-readme`로 비활성화 가능).
- **Stage S0 벤치마크**: `python -m ffAnalogNpu.core.benchmarkS0` — `artifacts/s0Benchmark.json` 생성.
- **Stage S1 Analog Co-Sim**: `python -m ffAnalogNpu.sim.benchmarkS1` — `artifacts/s1SpecGate.json` 생성.
- **검증 게이트**: `pytest -q` — 커밋 또는 단계 전환 전 반드시 통과해야 합니다.
- **에이전트 계약**: [src/ffAnalogNpu/types.py](src/ffAnalogNpu/types.py) (고정 상수 및 `ClassifierProtocol` / `MacBackendProtocol`), [doc/swOpord.md](doc/swOpord.md) (원자적 유닛 명세 및 AST 게이트).

---

## Canonical Spec (단일 진실 원천)

3개 계획 문서는 모두 아래 고정 상수를 기준으로 합니다:

- **Task & Classes**: `C = 4` classes (`cat_0..cat_3`), `4`개 그룹 (`doc_slide`, `doc_hwpx`, `doc_md`, `media_img`), `FEATURE_DIM = 32`, `SyntheticClusterDataset` (`global_decay`, `subgroup_drift`, `structural_label_swap`), 고정 시드 `[42, 101, 202]`.
- **Logical Width**: Hidden layer당 `D = 16` 뉴런 (`CwComp` 기준 클래스당 `4` 뉴런 이상; Mode A 기준선은 `32 -> 16`, Mode B는 Front-End 투영 후 `16 -> 16`).
- **Physical Crossbar**: `4x4` 단일 사분면 Unipolar N-MOSFET 배열 (`16` cells, `4` TIA channels, Signed Weight는 Option B 디지털 오프셋 차감).
- **Analog Rail & Reference**: $V_{DD,\text{analog}} = 5.0\,\text{V}$, 독립 정밀 기준전압 $V_{ref} = 2.048\,\text{V}$ (`REF3020` + Unity Buffer), 항상 $V_{DS} \ge 0$을 보장하는 단방향 입력 $\Delta V_{in} \in [0, +100\,\text{mV}]$.
- **Truth Sources**:
  - `Digital Shadow Weights (RAM)`: 가중치 업데이트 및 Refresh 목표값의 진실 원천.
  - `Analog Gate Capacitors (100 nF C0G/film)`: 물리적 Forward MAC 연산의 진실 원천.
- **Transport Link**: `H2–H3` Bring-up용 `USB-CDC` (CRC-8 프레이밍 바이너리 패킷, 타임아웃 `50 ms`, 최대 1회 재시도); 동일 인터페이스 뒤에서 `SPI`로 교체 가능.

---

## 디렉터리 구조

- `README.md` / `README.ko.md` — 마스터 스펙, 경계 및 Vendored 기준선 안내.
- `softwarePlan.md` — Software Track (`Stage S0`–`S2`): FF Core, Analog Co-Sim, Host Runtime, Clamped LLM Calibrator.
- `hardwarePlan.md` — Hardware Track (`Stage H0`–`H3`): 단일 사분면 `4x4` MOSFET Crossbar, TIA, `Arduino UNO Q` 펌웨어, HIL 테스트.
- `doc/swCoaMdmp.md` — Software Track MDMP COA (`S1 / S2 / S3`) 및 `Why (cmd intent)`.
- `doc/hwCoaMdmp.md` — Hardware Track MDMP COA (`H1 / H2 / H3`) 및 `Why (cmd intent)`.
- `doc/swFullMdmp.md` — `Stage S0`, `S1`, `S2` 및 Zero-Trust 워커 격리 Full-Cycle MDMP.
- `doc/swOpord.md` — `Neon` 오케스트레이터 + `--no-tools` `pi-shell` 워커용 원자적 OPORD (`Unit S0.0`–`S2.3`).
- `doc/depthProbeFindings.md` — `L=256`, `Spiral`, `Drift`, `Analog` 실측 결과 요약.
- `.gitignore` — 시크릿(`.env*`), 캐시, 바이너리 제외 (`artifacts/*.json`, `artifacts/*.csv` 추적 허용).

---

## Vendored Baseline (`src/llmCalibratorSim/`)

외부 작업 공간 결합 없이 오프라인으로 드리프트 시나리오와 안전 보정 테스트를 실행할 수 있도록 Pure-NumPy 기준선 모듈을 내장했습니다:

- `ffModel.py` — L2-norm + `mean(h^2)` 기준선 (`Mode A`), `GroupParams`, `replayUpdate`.
- `calibrators.py` — `ClampedLlmCalibrator`, `DELTA_BOUNDS`, `GlobalPidCalibrator`, `PerGroupPidCalibrator`, `DeterministicRuleOracle`, `OpenAiCompatibleBackend`, `PiCliBackend`.
- `sanitizer.py` — 엄격한 8-key Zero-PII JSON 텔레메트리 Sanitizer.
- `driftEnv.py` & `stressTrajectory.py` — 3-시나리오 드리프트 벤치마크 + `ActivityGatedFeedback`.
- 계승된 하드웨어 설계 교훈: 외부 `100 nF` C0G/film 게이트 커패시터 ($\Delta V_{inj} \ll 1\,\text{LSB}$); `TP/FP/FN` + `raw_goodness_G` 텔레메트리 및 Hard Step Clamping; 저-$V_{th}$ MOSFET (`ALD1106` / 선별된 `BSS138`, `2N7000` 사용 금지).

---

## 시스템 아키텍처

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
