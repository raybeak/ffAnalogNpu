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

## RTG 재현 가이드 (모든 OS 환경)

Linux, macOS, Windows 어느 환경에서든 아래 원자적 단계를 순서대로 따라 오프라인 PoC 벤치마크와 실시간 AI Meta-Calibrator를 바로 재현할 수 있습니다.

### Step 0 — 사전 요구 사항
- **Python `3.11+`** (`3.12` 검증 완료) 및 `git`
- **Pure NumPy + Python stdlib 전용** — GPU, CUDA, PyTorch 의존성 없음

### Step 1 — Clone 및 격리 가상환경 구성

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

### Step 2 — 오프라인 검증 게이트 (API 키 불필요)
모든 핵심 벤치마크와 테스트는 외부 크리덴셜 없이 100% 오프라인으로 동작합니다:
```bash
pytest -q
python -m ffAnalogNpu.core.benchmarkS0
python -m ffAnalogNpu.core.stressBench
python -m ffAnalogNpu.sim.analogTrain
python -m ffAnalogNpu.calib.liveEval --backend oracle --cycles 14
```

### Step 3 — 실시간 AI Meta-Calibrator 연동 (사용자 본인 API)
환경 변수 템플릿으로 [.env.example](.env.example)을 참고하세요. 실제 API 키를 저장소에 커밋하거나 CLI 인자로 직접 전달하지 마세요.

#### 3a. 로컬 OpenAI-Compatible 서버 (Ollama / vLLM / LM Studio)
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

#### 3b. 클라우드 OpenAI-Compatible API (OpenAI / OpenRouter / Custom Gateway)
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
- CLI 플래그로 직접 덮어쓰기도 지원합니다: `--base-url <url> --model <id> --timeout <sec> --out <path>`.

#### 3c. 선택적 Pi CLI (`--backend pi`)
```bash
python -m ffAnalogNpu.calib.liveEval --backend pi --model "<provider/model>" --thinking off --cycles 14 --timeout 30
```
*(Reasoning 지원 모델은 숨겨진 CoT 지연이나 output token 소진을 막기 위해 `--thinking off` 유지를 권장합니다.)*

### Step 4 — 출력 JSON 해석
- `parseSuccessRate`: 유효한 clamped JSON으로 파싱된 비율 (정상 엔드포인트 기준 `1.0` 기대).
- `rollbackCount`: 오프라인 `SafeAdvisoryCalibrator` accept-test 게이트가 롤백한 제안 횟수.
- `watchdogTripped`: 기본값 `false`; 연속 parse/sanitizer/regression fault 발생 시 `true`로 전환되며 안전한 로컬 PID fallback으로 전환됨.
- `p99CallMs`: 백엔드 호출당 $p_{99}$ wall-clock 응답 시간 (`ms`).
- `errorCount` / `lastError`: 시크릿이 포함되지 않은 예외 카운터 및 마지막 진단 에러 메시지 (정상 시 `0` / `""`).

---

## 진입점 (Human & AI Agent Reference)

- **대화형 / CLI Depth Probe**: `python -m ffAnalogNpu.core.depthProbe` (플래그 생략 시 `L`, `best-epoch`, `clip` 등을 순차 입력; `-L <int>`, `--best-epoch` / `--no-best-epoch`, `--clip` / `--no-clip`, `--dataset {cluster,spiral,drift}`, `--analog`, `--raw-crop`, `--prev-crop`, `--epochs` 지원; 실행 시 [README.md](README.md) 말미 타임스탬프 결과 자동 갱신, `--no-update-readme`로 비활성화 가능).
- **Stage S0 벤치마크**: `python -m ffAnalogNpu.core.benchmarkS0` — `artifacts/s0Benchmark.json` 생성.
- **Stage S1 Analog Co-Sim**: `python -m ffAnalogNpu.sim.benchmarkS1` — `artifacts/s1SpecGate.json` 생성.
- **비선형 Spiral & 회귀 스트레스 벤치마크**: `python -m ffAnalogNpu.core.stressBench` — `artifacts/b2StressBench.json` 생성.
- **True Analog-in-the-Loop 학습**: `python -m ffAnalogNpu.sim.analogTrain` — `artifacts/b3AnalogTrain.json` 생성.
- **Track 2 아날로그 경계점 Sweep**: `python -m ffAnalogNpu.sim.analogSweep` — `artifacts/t2AnalogBreakingPoint.json` 생성.
- **실시간 Meta-Calibrator 평가**: `python -m ffAnalogNpu.calib.liveEval --backend {oracle,flaky_mock,openai,pi}` — `artifacts/c2LiveCalibReport.json` (또는 `--out <path>`) 생성.
- **검증 게이트**: `pytest -q` — 커밋 또는 단계 전환 전 반드시 통과해야 합니다.
- **에이전트 계약**: [src/ffAnalogNpu/types.py](src/ffAnalogNpu/types.py) (고정 상수 및 `ClassifierProtocol` / `MacBackendProtocol`), [doc/swOpord.md](doc/swOpord.md) (Stage S0–S2 OPORD), [doc/swPhase2Opord.md](doc/swPhase2Opord.md) (Phase 2 OPORD).

---

## 모델 변형 및 설계 이유 (`BP`; `S1`; `S2`; `S3`)

- **`BP` (`BpMlpBaseline`)**: **Pre-RMSNorm Residual MLP + L2 gradient-norm clipping** (`D=16`, ReLU, Cross-Entropy, `resScale = 1 / sqrt(L)`, `maxGradNorm = 1.0`).
  - *설계 이유*: 단순 순차 MLP의 심층 기울기 폭발·소실(gradient kaboom)을 제거해, $L=16\text{–}64$ 및 소자 편차가 있는 Analog Crossbar 환경에서도 공정한 현대적 Digital/BP 대조군 역할을 하도록 개선했습니다.
- **`S1_cropOff` (`FfModelS1`, `useCropSkip=False`)**: Backpropagation-free Forward-Forward에 L2 Normalization, **Class-wise Competitive Goodness (`CwComp`)** (클래스당 `4` 뉴런), **Symmetric Balanced Loss (`SymBa`)** ($\log(1 + e^{-\alpha(g_{\text{pos}} - g_{\text{neg}})}) $)를 결합한 모델.
  - *설계 이유*: 역전파 weight-transport와 별도 synthetic negative pass를 제거해 입력당 단일 순전파만으로 Unipolar Analog MAC 타일에 직접 사상되도록 설계했으며, Skip 라우팅이 없을 때 발생하는 깊이별 Rank 감쇠를 측정하는 대조군 역할을 합니다.
- **`S1_cropOn` (`FfModelS1`, `useCropSkip=True`)**: `S1`에 **Fixed-Mask Crop Skip**을 추가해 고정 채널 구간을 원본 입력(`rawCrop`)과 직전 은닉 상태(`prevCrop`)에 할당하고, 나머지 `computeDim = D - rawCrop - prevCrop` 채널만 신규 ReLU 연산에 배정합니다 (예: `2/2/12`, `4/4/8`).
  - *설계 이유*: 추가 Analog MAC이나 잔차 가산기(residual adder) 하드웨어 없이 단순 배선/인덱스 라우팅만으로 $L=16\text{–}64$ 심층 Rank 붕괴를 막고 원본 특징 기하를 보존합니다.
- **`S2_dopamine` (`FfModelS2`)**: `S1_cropOn`의 각 층 $\ell \in [1, L]$ 업데이트를 비음수(non-negative) 전역 보상-오차 Dopamine 게이트 $m_\ell(t) = \frac{\log(\ell+1)}{\log(L+1)} \cdot \text{clip}(1 - \bar{R}_t,\, 0.05,\, 1.0)$ ($\bar{R}_t$ = EMA 보상)로 변조하는 모델.
  - *설계 이유*: `SymBa` 손실과의 이중 부호 반전(double-negative reverse learning)을 피하기 위해 비음수 게이트를 사용하며, 정확도가 높을 때 불필요한 가중치 쓰기를 억제해 Analog 커패시터 Refresh/NVM 마모를 줄이고 Depth-$\log$ 스케일로 초기 층 안정성과 깊은 층 적응 속도를 동시에 확보합니다.
- **`S3_perturb` (`FfModelS3`)**: Backpropagation-free **Two-Point Antithetic Perturbation** ($\pm\xi$, $\sigma_\xi = 0.08$ 노드 섭동 기반 ES + Fixed-Mask Crop Skip).
  - *설계 이유*: `CwComp` 클래스 레이블 결합을 제거해 동일한 순전파 전용 하드웨어에서 연속 회귀나 RL 보상 같은 임의의 스칼라 목적함수를 최적화하기 위함이며, Task-agnostic 범용성을 얻는 대신 순전파 $2\times$ 평가 및 높은 분산 트레이드오프를 가집니다.

---

## 원자적 모듈 맵 (`IN -> Logic -> OUT`)

- **`core/benchmarkS0.py`**: `SyntheticClusterDataset` (3개 시드 `[42, 101, 202]`, $L \in \{2, 4\}$) $\rightarrow$ `BP`, `ModeA_copied`, `S1_cropOff`, `S1_cropOn`, `S2_dopamine`, `S3_perturb` 학습/평가 및 `effectiveRank` 산출 $\rightarrow$ `artifacts/s0Benchmark.json`.
- **`core/depthProbe.py`**: CLI/대화형 설정 (`L`, `dataset`, `analog`, `crop`, `clip`, `bestEpoch`) $\rightarrow$ 심층 레이어 및 선택적 `4x4` Analog 추론 Sweep (`readmeUpdater.py`) $\rightarrow$ stdout JSON 출력 및 `README.md` `LATEST_PROBE` 테이블 갱신.
- **`core/stressBench.py`**: 3-seed 4-arm `spiral` ($L=4$) + 연속 16D `sin` 회귀 ($L=2$) $\rightarrow$ 비선형 경계 및 Task-agnostic `S3` MSE 감소율 스트레스 검증 $\rightarrow$ `artifacts/b2StressBench.json`.
- **`sim/analogMac.py` & `sim/benchmarkS1.py`**: 학습된 `S1`/`S2` 가중치, `adcSweep=(6, 8, 10, 12)`, $\sigma_{Vth}=0.10$ $\rightarrow$ 벡터화 `4x4` Unipolar MOSFET Crossbar Twin (`matmulTiledFast`) + 1-Hot 4-Pulse 셀별 PI Trim (`OneHotPerCellPiTrim`) + `SafeAdvisoryCalibrator` 검증 $\rightarrow$ `artifacts/s1SpecGate.json`.
- **`sim/analogTrain.py` & `sim/analogSweep.py`**: $\sigma_{Vth} \in \{0.10, 0.20, 0.30\}$, `adcBits` $\in \{6, 8, 10\}$, `droopDecay` $\in \{1.0, 0.995, 0.980, 0.950\}$, $L \in \{4, 8, 16\}$ $\rightarrow$ True Analog-in-the-Loop 학습(ADC 양자화/Droop 포함) 및 경계점 Sweep (`BP_mismatched` vs `S1_cropOn` vs `S2_dopamine`) $\rightarrow$ `artifacts/b3AnalogTrain.json` & `artifacts/t2AnalogBreakingPoint.json`.
- **`calib/safeCalibrator.py` & `calib/liveEval.py`**: 14-cycle `compound_shock` 스트림 + `{oracle, flaky_mock, openai, pi}` $\rightarrow$ 8-key Zero-PII Sanitizer $\rightarrow$ LLM/Oracle JSON 제안 $\rightarrow$ `DELTA_BOUNDS` Hard Clamp $\rightarrow$ 오프라인 Accept-Test/Rollback + Watchdog PID Fallback $\rightarrow$ `artifacts/c2LiveCalibReport.json` (또는 `--out`).
- **`runtime/{chunkStreamer.py, transport.py, hostLoop.py}`**: Activation 청크 + 보정 명령 $\rightarrow$ Zero-Writeback RAM 링 버퍼 (`ChunkStreamer`) + CRC-8 프레이밍 USB-CDC/SPI Loopback (`LoopbackUnoQTransport`) + 프로세스 격리 Behavior Tree (`p99 < 20 ms`, `SAFE_FALLBACK`) $\rightarrow$ `tests/testS2*.py`로 검증.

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

---

## Track 2 아날로그 경계 조건 분석 및 후속 검증 항목

- **검증 조건 (`seeds=[42, 101, 202]`, `artifacts/t2AnalogBreakingPoint.json`)**:
  - `piTrimAblation`: `L=4`, `adcBits=10`에서 `usePiTrim` `False` vs `True` 및 $\sigma_{Vth} \in \{0.10, 0.20, 0.30\}$ 비교.
  - `adcDroopCliff`: $\sigma_{Vth}=0.15$, `L=4`, `usePiTrim=True`에서 `adcBits` $\in \{6, 8, 10\}$ $\times$ `droopDecay` $\in \{1.0, 0.995, 0.980, 0.950\}$ 격자 탐색.
  - `deepAnalogScaling`: $\sigma_{Vth}=0.15$, `adcBits=10`, `usePiTrim=True`에서 $L \in \{4, 8, 16\}$ 깊이 확장 (`BP_mismatched` vs `S1_cropOn` vs `S2_dopamine`).
- **관찰된 물리적 메커니즘**:
  - **Pre-RMSNorm Residual `BP` 안정화**: `BP`의 심층 기울기 소실·폭발이 해소되면서 $L=16$ 아날로그 환경에서도 붕괴 없이 수렴.
  - **On-Chip 재학습의 정적 편차 자가 보상**: 시분할 단일 `4x4` 타일에서 Analog-in-the-Loop 학습 시 `usePiTrim=False` 및 높은 $\sigma_{Vth}$ 조건에서도 가중치가 고정 편차를 학습으로 흡수.
  - **Option B 차분 + Normalization의 Uniform Droop 상쇄**: $(x^+ - x^-)$ 차분이 공통 DC 게이트 droop 오프셋을 상쇄하고 `l2Normalize`/`_rmsNorm`이 균일 게인 축소를 흡수해 균일 droop만으로는 급격한 붕괴가 발생하지 않음; 반면 `S2_dopamine`은 깊은 층에서 depth-$\log$ 초기 층 감쇠로 시드 간 편차가 증가.
- **후속 검증 필요 항목**:
  - **비균일 셀 Leakage 및 포화**: 셀별 독립적인 `rLeak` 편차, `thermalNoiseStd` 증가, `3–4 bit` 극저해상도 ADC, TIA 포화 클리핑(`0.2..2.048 V`)에서의 실제 붕괴 한계선 도출.
  - **Static Digital-to-Analog 배포**: On-chip 재학습 없이 디지털 학습 가중치를 미보정 아날로그 타일에 그대로 이식할 때 `OneHotPerCellPiTrim`의 순수 방어 효과 분리 측정.
  - **후속 소프트웨어 Track**: **Track 1** (`liveEval`의 `structural_label_swap` / 회복 구간 분리로 `LLM > PID` 검증); **Track 3** (`D=32/64` 폭 확장 및 `S3` 다중 섭동 페어); **Track 4** (`Stage S2` 런타임 fault-injection 및 10,000-tick soak 테스트).
