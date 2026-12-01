# Software Track MDMP & COA Comparison (`ffAnalogNpu`)

## 1. Commander's Intent (`cmd intent`)
- **Primary Goal**: Empirically test Backpropagation (BP)-free Forward-Forward (FF) mechanisms (`crop(featmap) + crop(dataset)`, continuous depth-normalized dopamine $m_\ell(t)$, Fast PI + Advisory LLM control) to narrow or close the BP gap on edge hardware.
- **Invariants**:
  - **KISS & Atomic Changeable**: Pure NumPy stack (`.venv` ready); every block (loss, norm, crop skip, dopamine modulator, calibrator) is swappable behind a narrow interface.
  - **Self-Contained Vendored Baseline**: Reuse vendored modules in `src/llmCalibratorSim/` (`ffModel.py`, `calibrators.py`, `sanitizer.py`, `driftEnv.py`) with zero external workspace coupling.
  - **Safe Calibration**: Advisory-only LLM (`TP/FP/FN` + `G`, zero-PII sanitizer, hard clamps, accept-test, rollback, watchdog).
  - **Test Fast, Expand Later**: Validate first on copied `SyntheticClusterDataset` (`C=4`, `D=16`, seeds `[42, 101, 202]`, 2–4 layers) before adding harder nonlinear/regression stress benchmarks.

---

## 2. Key Architectural Decisions & `Why (cmd intent)`

- **Decision D-S1 — Non-centered L2-norm + `g = mean(h^2)` (No Centered LayerNorm)**:
  - *Why (`cmd intent`)*: Centered `LayerNorm` forces mean $\equiv 0$ (collapsing mean goodness); matching copied `ffModel.py` preserves **Copy-Only Reuse** and **KISS** while guaranteeing non-zero signal (`assert g.std() > 0`).
- **Decision D-S2 — Fixed-Mask `[crop(x_raw), crop(h^{l-1}), compute]` Skip Wiring**:
  - *Why (`cmd intent`)*: Preserves raw input detail and intermediate Effective Rank across depth using pure routing (zero analog adder circuits), directly supporting **BP-replacement depth scaling** and **Hardware KISS**. Verified via `crop on/off` ablation.
- **Decision D-S3 — Continuous Depth-Normalized Dopamine $m_\ell(t) = \frac{\log(\ell+1)}{\log(L+1)} \tilde{M}_t$ ($\ell \in \{1..L\}$)**:
  - *Why (`cmd intent`)*: Binary `+1/-1` throws away how good/bad the network is doing globally, and 0-indexing zeros out layer 1 ($\log 1 = 0$). Continuous normalized $\tilde{M}_t$ reflects general-scope goodness, while $\frac{\log(\ell+1)}{\log(L+1)}$ keeps early layers stable against Moving Representation without adding complex backprop paths.
- **Decision D-S4 — Non-Negative Gate in `S2` ($\tilde{M}_t \in [0, 1]$) vs. Signed Two-Point Perturbation in `S3` ($\tilde{M}_t \in [-1, 1]$)**:
  - *Why (`cmd intent`)*: Multiplying `SymBa` by negative $M_t$ causes Double-Negative reverse learning; using $\tilde{M}_t = \text{clip}(1 - R_t, 0, 1)$ in `S2` keeps `SymBa` safe while saving analog writes when accuracy is high. Conversely, `S3` uses **Two-Point Antithetic Perturbation** ($R(h+\xi) - R(h-\xi)$) so signed continuous $\tilde{M}_t = \tanh((R_t - \bar{R}_t)/(\sigma_R + \epsilon))$ forms a mathematically valid task-agnostic estimator.
- **Decision D-S5 — Phased Benchmark Scope (Verify Existing Dataset First)**:
  - *Why (`cmd intent`)*: Honors **KISS & Fast Empirical Testing**; avoid premature benchmark engineering until `S1/S2/S3` run end-to-end against `BP` on copied `SyntheticClusterDataset`. Add harder nonlinear/regression stress tasks only after baseline verification.

---

## 3. Course of Action (COA) Development

### COA S1: Pure Local Metric FF (`CwComp + SymBa + Fixed-Mask Crop Skip`)
- Single-pass `CwComp` (4 neurons/class) + `SymBa` + fixed-mask `[crop(x_raw), crop(h^{l-1}), compute]`. Fast PI + Clamped Advisory LLM tune $\alpha$, $\eta$, and class margins.

### COA S2: Hybrid Continuous-Dopamine FF (`COA S1` + Non-Negative $m_\ell(t)$ Gate)
- Keeps `CwComp + SymBa` direction; scales layer $\ell$ update by $m_\ell(t) = \frac{\log(\ell+1)}{\log(L+1)} \cdot \text{clip}(1 - R_t, 0, 1)$ (zero sign cancellation). Fast PI tracks baseline; Slow Advisory LLM adjusts target/tactics. Maps directly to 2-LED PWM pulse duration in `H2`.

### COA S3: Task-Agnostic Dopamine FF (`Two-Point Antithetic Perturbation` + Signed $m_\ell(t)$ + Crop Skip)
- Drops `CwComp`/negative contrast; uses antithetic perturbation $\pm\xi$ with signed continuous RPE $\tilde{M}_t = \tanh((R_t - \bar{R}_t)/(\sigma_R + \epsilon))$ and depth factor $\frac{\log(\ell+1)}{\log(L+1)}$. Truly task-agnostic (classification, regression, RL).

---

## 4. COA Comparison (`mdmp-redteam` Semicolon Format)

`coa;coreApproach;pros;cons;resourceCost;primaryRisk`

- `COA S1`;`L2-norm + mean(h^2) + CwComp + SymBa + fixed-mask Crop Skip`;`Fastest convergence, lowest variance, single-pass inference, clean drop-in on 4x4 MAC`;`Classification-only (discriminative); preserves features rather than inventing deep credit-assigned features`;`Low (pure NumPy, ~sec per 3-seed run)`;`Plateaus below BP on deeper (>=4 layer) or non-classification tasks`
- `COA S2`;`COA S1 direction + non-negative depth-log dopamine m_l(t) in [0,1] + PI/LLM policy`;`Zero Double-Negative cancellation + tests continuous global goodness + cuts unnecessary analog writes + maps to PWM optical link`;`Still relies on CwComp class grouping for update direction`;`Low-Medium (small extra state for baseline/telemetry)`;`Over-damping updates if R_t saturates early`
- `COA S3`;`Two-Point Antithetic Perturbation + signed depth-log RPE m_l(t) in [-1,1] + Crop Skip`;`Mathematically valid task-agnostic BP replacement candidate (classification/regression/RL); no negative samples`;`2x forward evaluations per step + O(D) variance requiring more cycles than BP`;`Medium (higher cycle count in digital sim, same memory)`;`Slow convergence within practical cycle budget on D=16, 2-4 layers`

---

## 5. Stage S0 Verification Gates (All COAs)
1. `assert g.std() > 0` and `crop on/off` ablation logged.
2. 3-seed (`[42, 101, 202]`) mean, per-seed variance, convergence cycles, and Effective Rank ($\ge 0.5 D$) compared against equal-capacity `BP` MLP upper bound.
3. Sanitizer zero-PII + Clamped LLM accept-test/rollback `pytest` suite exits `0`.
