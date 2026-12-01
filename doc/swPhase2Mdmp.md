# Phase 2 Full-Cycle MDMP: Option B (BP-Replacement Stress & Analog Training) + Option C (Live LLM Calibration)

## 1. Mission Analysis

### Commander's Intent (`cmd intent` — Non-Negotiable)
- **Primary Goal**: Move beyond saturated `cluster` benchmarks and offline mock calibrators by (1) rigorously testing FF vs. fair BP on hard nonlinear, continuous regression, and **true Analog-in-the-Loop training** (`Option B`), and (2) validating `SafeAdvisoryCalibrator` against **real LLM backends** (`Ollama` / OpenAI-compatible / `PiCliBackend`) under escalating compound drift (`Option C`).
- **Invariants**:
  - **KISS & Atomic Changeable**: Pure NumPy + stdlib only; zero heavy ML framework bloat; every new benchmark or backend plugs cleanly into existing `ClassifierProtocol` and `CalibratorBackend`.
  - **Standalone GitHub Hygiene**: Zero OS-specific shell hooks, zero hardcoded local paths, zero secret leaks (`.env*` gitignored, offline CI passes with zero API keys).
  - **Honest Scientific Comparison**: Give `BP` a fair optimizer (Adam + He-init / optional residual) on hard nonlinear tasks so FF claims are never inflated against a handicapped baseline.

### Verified Facts & Logged Tactical Assumptions
- *Fact*: Current repo (`cdf7985`, `34 passed`) has `S0–S2` complete; `depthProbe --analog` currently trains digitally and evaluates forward MAC on `UnipolarMosfetCrossbar4x4` (~240s at `L=64` due to per-sample Python loops).
- *Fact*: `SafeAdvisoryCalibrator` is verified only with `DeterministicRuleOracle` and synthetic toxic/broken mocks; real LLM parse reliability and rollback behavior under `stressTrajectory.py` are unmeasured.
- *Tactical Assumption A1*: Vectorizing `UnipolarMosfetCrossbar4x4` tile evaluation in NumPy (`Unit B1`) unlocks practical `Analog-in-the-Loop` training (`Unit B3`) without changing device physics equations.
- *Tactical Assumption A2*: Automated `pytest` CI must remain 100% deterministic and offline (`DeterministicRuleOracle` + flaky mock); live `Ollama`/`PiCliBackend` execution (`Unit C2`) is gated behind an explicit `--live` CLI flag so CI never flakes on network/quota.

---

## 2. COA Development & Comparison

### A. Option B COAs (BP-Replacement Stress & Analog-in-the-Loop Training)
`coa;coreApproach;pros;cons;resourceCost;primaryRisk`

- `B-COA1 (Digital-Only Hard Tasks)`;`Add nonlinear spiral + regression benchmarks digitally; keep analog training deferred`;`Fastest to code; zero physics twin changes`;`Leaves the core hardware thesis (FF beats mismatched BP during analog training) untested`;`Low`;`Misses real-world analog-forward training dynamics`
- `B-COA2 (Vectorized Analog Twin + Nonlinear/Regression + Analog-in-the-Loop Training — Selected)`;`Vectorize analogMac.py (Unit B1) -> fair BP(Adam) vs S1/S2/S3 on Spiral & Regression (Unit B2) -> true Analog-in-the-Loop training under 10-15% V_th mismatch (Unit B3)`;`Tests both task generality (regression) and the true analog-NPU advantage (model-free FF vs mismatched BP) in pure NumPy`;`Requires careful parity check between scalar and vectorized analogMac`;`Low-Medium (pure NumPy, ~seconds per run)`;`S3 perturbation may need tuned sigma_xi decay + momentum to converge on spiral/regression`
- `B-COA3 (Full PyTorch CUDA Migration)`;`Rewrite S0-S2 in PyTorch to run massive datasets (CIFAR-10/100)`;`Matches academic image benchmarks`;`Violates KISS, breaks lightweight standalone NumPy install, slows edge/Pi portability`;`High (GB-scale dependency)`;`Scope creep away from 4x4 analog NPU PoC`

### B. Option C COAs (Live LLM Meta-Calibrator Validation)
`coa;coreApproach;pros;cons;resourceCost;primaryRisk`

- `C-COA1 (Ad-Hoc Manual Live Script)`;`Run stressTrajectory.py --live-llm manually and eyeball stdout`;`Zero new code`;`No Accept-Test/Rollback/Watchdog telemetry; non-reproducible`;`Low`;`Silent regression or parse failures go unmeasured`
- `C-COA2 (Structured Live Eval Harness + Offline Flaky CI + Opt-In Live Gate — Selected)`;`Wrap SafeAdvisoryCalibrator + stressTrajectory into liveEval.py measuring 5 hard metrics (endTestAcc, parseRate, clamps, rollbacks, p99Ms); deterministic CI uses Oracle+FlakyMock, --live flag runs Ollama/OpenAI/PiCli`;`Reproducible JSON report; tests real LLM safety guardrails without breaking offline CI; 100% standalone`;`Requires clean timeout and JSON-repair observability`;`Low-Medium`;`External LLM latency/rate limits during --live run (mitigated by bounded 14-cycle window & timeout fallback)`
- `C-COA3 (Always-On Live LLM Inside pytest)`;`Call live APIs on every pytest run`;`Continuous live check`;`Breaks offline git clone, leaks quota/cost, flaky CI`;`High (API cost + flakiness)`;`Unusable for external contributors`

---

## 3. Red Team & Wargame Evaluation (`mdmp-redteam` Format)

`finding;severity;attackOrFailureVector;mitigation;status`

- `RT-P2-1 (Vectorized vs Scalar Analog Physics Drift)`;`HIGH`;Vectorizing `UnipolarMosfetCrossbar4x4` could subtly alter `saturationCount`, RNG noise draw order, or Option B baseline subtraction, invalidating Stage S1 gates;`Keep existing scalar `matmul4x4` intact; add `matmulTiledBatch` or vectorized tile path with `< 1e-9` zero-noise parity test against scalar path in Unit B1`;`MITIGATED IN OPORD`
- `RT-P2-2 (Unfair BP Strawman on Nonlinear Spiral)`;`HIGH`;Plain SGD `BP` without momentum/Adam stuck at `38%` on spiral earlier, which would falsely inflate FF wins;`Give `BpAdamBaseline` in Unit B2 He-init + Adam optimizer (`lr=0.01`, `beta1=0.9`, `beta2=0.999`) so BP is a genuine strong upper bound`;`MITIGATED IN OPORD`
- `RT-P2-3 (Analog-Forward BP Gradient Mismatch Illusion)`;`MEDIUM`;In `Unit B3`, if BP is given exact digital knowledge of each MOSFET's random `vTh`, BP cheats (impossible on real hardware); conversely, if BP's backward pass uses nominal ideal `W` while forward uses mismatched `vTh` (`10-15%`), it models real physical model-mismatch accurately;`Explicitly document and test nominal-model BP vs. physical-forward FF in Unit B3`;`MITIGATED IN OPORD`
- `RT-P2-4 (Live LLM Secret Leakage or Hanging Calls)`;`CRITICAL`;`liveEval.py --live` could leak env keys in JSON reports or hang indefinitely if local Ollama/API stalls;`Never log `LLM_API_KEY` or raw headers; enforce `timeoutSec <= 20s`, strict `sanitizeTelemetryArray()`, and hard fallback to `noop` + watchdog counter`;`MITIGATED IN OPORD`
- `RT-P2-5 (S3 Regression Failure Mode)`;`MEDIUM`;`S3` Two-Point Perturbation can oscillate on continuous MSE regression if `sigmaXi` is fixed too large;`Add cosine `sigmaXi` decay + EMA momentum option in `S3` and verify MSE drops `>= 40%` from epoch 0 baseline`;`MITIGATED IN OPORD`

---

## 4. Final COA Recommendation & Verdict

- **Selected Architecture**: **`B-COA2` + `C-COA2`** (5 Atomic Units: `Unit B1 -> B2 -> B3 -> C1 -> C2`).
- **Execution Authority**: Orchestrator **`Neon`** executes all 5 units sequentially (or delegates bounded `<= 85 LOC` pure-NumPy helpers to `--no-tools` `pi-shell` workers behind the AST gate), enforcing every `OUT State` gate before advancing.
- **Verdict**: **`GO` for Phase 2 OPORD Execution** (`doc/swPhase2Opord.md`).
