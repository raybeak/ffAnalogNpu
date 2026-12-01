# Hardware Track MDMP & COA Comparison (`ffAnalogNpu`)

## 1. Commander's Intent (`cmd intent`)
- **Primary Goal**: Build a physically sound, benchtop-verifiable **4x4 MOSFET Analog MAC NPU PoC** driven by `Raspberry Pi` + `Arduino UNO Q`, with an atomic, low-risk upgrade path to **2-LED optical PWM `Yay/Nay` global modulation**.
- **Invariants**:
  - **KISS & Atomic Changeable**: Unipolar single-quadrant drive ($V_{DD}=5.0\,\text{V}$, $V_{ref}=2.048\,\text{V}$ via `REF3020`, $\Delta V_{in} \in [0, +100\,\text{mV}]$ so $V_{DS} \ge 0$ always); `ALD1106` or binned `BSS138` (never `2N7000`); `100 nF` C0G/film gate caps; `TMUX1108` mux; `OPA2340`/`OPA4320` TIAs with compensation cap $C_f$; 4-ch 12-bit SPI DAC (`DAC7564`).
  - **Weight-Stationary First**: Prove `4x4` static weights + streaming 4D activations (`Stage H1–H2`) before enabling `D=16` time-multiplexed tiling (`Stage H3`).
  - **Observability & Safety**: Non-destructive 1-hot 4-pulse per-cell PI trim LUT (never read floating `Gate Cap` with ADC directly); fail-safe BT state on calibration fault.

---

## 2. Key Hardware Decisions & `Why (cmd intent)`

- **Decision D-H1 — Unipolar Single-Quadrant Drive ($V_{DS} \ge 0$) + Option B Offset Subtraction**:
  - *Why (`cmd intent`)*: Eliminates Drain/Source quadrant reversal, body-diode conduction, and 32-FET/8-TIA wiring complexity — maximally **KISS** while staying physically valid on a single `5 V` analog rail.
- **Decision D-H2 — Soldered Perfboard/Dead-Bug + Guard Ring + TIA Compensation Cap $C_f$**:
  - *Why (`cmd intent`)*: `<2% / 100 ms` droop on `100 nF` allows only $\sim 44\,\text{nA}$ leakage (which solderless breadboards exceed), and 4-cell capacitance can make `OPA2340` oscillate. Solving both up front prevents false failures in `Stage H0–H1`.
- **Decision D-H3 — Pivot Optical `H2` from Single RGB LED to 2-LED (`Blue` / `Red`) + 2 Isolated Photodiodes + PWM**:
  - *Why (`cmd intent`)*: A single bare photodiode cannot distinguish RGB wavelengths (`Codex` CRITICAL finding). Two spatially separated LEDs (`Blue = +M / Yay`, `Red = -M / Nay`, both OFF = `Hold`) in shielded tubes facing 2 cheap photodiodes (`BPW34`) give **zero color crosstalk**, $\mu\text{s}$ speed, and **PWM pulse-width encoding** for continuous $|\tilde{M}_t|$ — strictly **KISS & Atomic Changeable** (bypassable with 1 jumper).
- **Decision D-H4 — Separate LED LDO + Strobe Timing (No Switching During ADC MAC Read)**:
  - *Why (`cmd intent`)*: Prevents LED driver current spikes on the `5 V` rail from corrupting micro-amp TIA summation (`GLM` finding).
- **Decision D-H5 — Keep `COA H3` (Direct Optical Gate Charging) on `HOLD` Until `H2` Passes**:
  - *Why (`cmd intent`)*: Silicon photodiodes have strong Red/Blue responsivity asymmetry and $\sim 10\,\text{ms}$ charge times on `100 nF`; isolating `H3` as a post-H2 `1x1` research test protects **KISS** delivery of the core `4x4` MAC PoC.

---

## 3. Course of Action (COA) Development

### COA H1: Pure Electrical `4x4` Analog MAC Baseline
- `4x4` unipolar MOSFET crossbar (16 cells, 4 TIAs + $C_f$, Option B digital offset) on soldered perfboard/guard ring + `DAC7564` + `TMUX1108` + `100 nF` caps + `Arduino UNO Q` 1-hot 4-pulse per-cell PI trim. Global $m_\ell(t)$ handled electrically in firmware.

### COA H2: Electrical `4x4` MAC + 2-LED PWM Optical Global Modulator (`Jumper-Bypassable`)
- Identical `4x4` electrical MAC core as `COA H1`, plus an isolated **2-LED (`Blue` / `Red`) → 2-Photodiode (`BPW34`)** optical link powered by a separate LDO and strobed outside ADC MAC windows. Pulse width encodes continuous $|\tilde{M}_t|$; both LEDs OFF = `Hold`.

### COA H3: Direct Optoelectronic `1x1` → `1x4` Exploration (`HOLD — Post-H2`)
- Per-cell photodiode bridge directly nudging `100 nF` Gate Cap voltage via Blue/Red LED pulses (true physical in-situ optical 3-factor update), gated behind `1x1` photocurrent/asymmetry/dark-clamp characterization and DAC/pulse-width $\xi$ dither definition.

---

## 4. COA Comparison (`mdmp-redteam` Semicolon Format)

`coa;coreApproach;pros;cons;resourceCost;primaryRisk`

- `COA H1`;`Pure electrical 4x4 unipolar MOSFET MAC (perfboard + C_f) + 1-hot 4-pulse PI trim`;`Highest first-build success rate; minimal BOM; cleanest oscilloscope ground truth for linearity and droop`;`Does not physically test optical global modulation yet`;`Low (base 4x4 BOM only)`;`UNO Q pin/SPI bottlenecks or H3 tile-reload overhead`
- `COA H2`;`COA H1 4x4 MAC + 2-LED (Blue/Red) PWM -> 2 shrouded photodiodes + separate LDO/strobe`;`Zero color crosstalk; encodes continuous |M_t| via PWM; galvanically isolated; 1-jumper atomic bypass`;`Terminates at MCU/switch gate rather than directly charging MOSFET gate caps`;`Low-Medium (base BOM + 2 LEDs + 2 BPW34 + LDO + tubes)`;`Optical receiver timing mismatch or ambient leak if shrouds are loose`
- `COA H3`;`1x1 -> 1x4 per-cell photodiode bridge directly charging/discharging 100 nF Gate Caps`;`True physical in-situ optical weight update; closest to 3D optoelectronic North Star`;`Blue/Red silicon responsivity asymmetry, ~10 ms/pulse charge time, hard breadboard control`;`Medium-High (per-cell optical bridge, diffuser, dark-clamp switch)`;`Uncontrolled gate drift and asymmetric charge rates causing immediate divergence`

---

## 5. Stage H0–H1 Verification Gates (All COAs)
1. `Stage H0`: Verify `Arduino UNO Q` SPI/ADC/GPIO pin budget and voltage/current protection limits; single-cell sweep on soldered test rig $V_{gate} \in [2.8, 5.0]\,\text{V}$ ($V_{GS} \in [0.75, 2.95]\,\text{V}$), $\Delta V_{in} \in [0, 100\,\text{mV}]$ achieves $R^2 \ge 0.98$, nonlinearity $< 3\%$.
2. `Stage H1`: `1x4` column TIA Virtual Ground holds $2.048\,\text{V} \pm 2\,\text{mV}$ with $C_f$ stability verified; `100 nF` droop $< 2\%$ over $100\,\text{ms}$; 4-input summation linearity error $< 3\%$ RMS.
