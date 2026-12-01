# Hardware Track Plan (`ffAnalogNpu`)

All constants (`4x4` array, `16` MOSFETs, `4` TIA channels, $V_{DD,\text{analog}} = 5.0\,\text{V}$, $V_{ref} = 2.048\,\text{V}$, $\Delta V_{in} \in [0, +100\,\text{mV}]$) follow the Canonical Spec in `README.md`.

---

## 1. Goal & KISS Hardware Philosophy

Build a physically sound, breadboard/protoboard-friendly **4x4 Unipolar MOSFET Analog MAC PoC** driven by `Raspberry Pi` + `Arduino UNO Q`:
- **Single-Quadrant Unipolar Drive ($V_{DS} \ge 0$ Always)**: Eliminates Drain/Source swapping, negative-rail requirements, and body-diode conduction.
- **Weight-Stationary First, Tiling Second**: Stages `H1–H2` validate `4x4` static weights with streaming 4D activations first; `Stage H3` adds `D=16` time-multiplexed tiling only after H2 passes.
- **Locked Signed-Weight Choice (Option B)**: `16` MOSFETs (`4x4`) + `4` TIA channels + digital baseline offset subtraction (avoids 32-FET / 8-TIA breadboard complexity).

---

## 2. Corrected Analog Circuit Topology & BOM

### A. Single-Quadrant Unipolar Crossbar
- **Power & Reference**:
  - Analog rail: $V_{DD,\text{analog}} = 5.0\,\text{V}$ (clean LDO-filtered 5V supply).
  - Independent precision reference: **$V_{ref} = 2.048\,\text{V}$** (`REF3020` 0.2% shunt/series ref + dedicated unity-gain buffer Op-Amp capable of sinking crossbar current; never ratiometrically derived from noisy $V_{DD}$).
- **Cell Biasing (Deep Triode, Zero Quadrant Reversal)**:
  - **Column Source buses** tie to **4x TIA Virtual Ground nodes** clamped at $V_{ref} = 2.048\,\text{V}$.
  - **Row Drain inputs** receive strictly positive swings: $V_{in,i} = V_{ref} + \Delta V_{in,i}$ with $\Delta V_{in,i} \in [0, +100\,\text{mV}]$.
  - **Input Attenuator**: Each of the 4 row DAC outputs ($0\text{--}2.048\,\text{V}$, 12-bit) passes through a precision resistor divider ($1/20.48$) + buffer into $V_{ref} + \Delta V_{in,i}$, preserving full 12-bit resolution inside the $0\text{--}100\,\text{mV}$ linear Deep Triode window.
  - **MOSFET Selection (Inheriting `RT3-08`)**: Low-$V_{th}$ matched N-MOSFET array **`ALD1106`** ($V_{th} \approx 0.7\,\text{V}$, 4 matched FETs/package, 4 packages = 16 cells) or pre-binned **`BSS138`** ($V_{th} < 1.5\,\text{V}$). Standard `2N7000` is explicitly prohibited due to $V_{th}$ up to $3.0\,\text{V}$.
  - **Gate Bias & Overdrive**: $V_{cap,ij} \in [V_{ref} + V_{th}, 5.0\,\text{V}] \approx [2.8, 5.0]\,\text{V}$ gives overdrive $V_{ov} = V_{GS} - V_{th}$ up to $2.2\,\text{V}$, so $V_{DS}/V_{ov} \le 0.05$ (Deep Triode linearity).
  - **TIA Output**: $I_{D,ij} \ge 0$ flows strictly Drain $\to$ Source into the TIA summing node, producing $V_{out,j} = 2.048\,\text{V} - R_f \sum_i I_{D,ij} \in [0.2\,\text{V}, 2.048\,\text{V}]$ — directly inside the `3.3V` ADC input range of `Arduino UNO Q` with zero clipping.
  - **Signed Input Handling**: Hidden FF activations after ReLU are naturally $\ge 0$; signed first-layer inputs split cleanly into positive/negative passes on the host.

### B. Locked Peripheral BOM (No Contradictions)
- **Row Input DAC**: 1x 4-channel 12-bit SPI DAC (`DAC7564` or `AD5624R`; `MCP4922` removed as 2-ch).
- **Gate Refresh DAC**: 1x 12-bit SPI DAC (`MCP4921` or channel from 2nd `DAC7564`, $0\text{--}5\,\text{V}$ range) driving the refresh Mux.
- **Gate Refresh Mux**: 2x low-leakage, low-$Q_{inj}$ 8:1 Analog Mux (**`TMUX1108`**, $Q_{inj} \approx 1\text{--}3\,\text{pC}$, off-leakage $< 1\,\text{nA}$; `CD4051` and `DG408` rejected).
- **Gate Storage Capacitors (Inheriting `RT3-01 / RT3-03`)**: 16x external **`100 nF` C0G/polypropylene film capacitors** (reference ground or $V_{ref}$).
  - Charge injection step: $\Delta V_{inj} = Q_{inj}/C_{gate} \approx 3\,\text{pC} / 100\,\text{nF} = 30\,\mu\text{V} \ll 1\,\text{LSB}_{12b}$ ($1.22\,\text{mV}$ @ $5\,\text{V}$).
  - Droop rate at $1\,\text{nA}$ leakage: $dV/dt = 10\,\text{mV/s}$ ($\le 1\,\text{mV}$ over $100\,\text{ms}$ refresh interval).
- **TIA Op-Amp**: Low-$V_{os}$, rail-to-rail **`OPA2340`** (2x dual) or **`OPA4320`** (1x quad), $V_{os} \le 150\,\mu\text{V}$ with feedback compensation capacitor $C_f$ in parallel with $R_f$ (`MCP6004` rejected due to $4.5\,\text{mV}$ $V_{os}$).
- **Assembly Substrate (`Stage H0–H1`)**: Use soldered perfboard/dead-bug + guard ring for `100 nF` droop tests (standard solderless breadboard leakage $\sim 44\,\text{nA}$ violates `<2%/100ms` droop gate).
- **Optional Optical `Yay/Nay` Add-On (`COA H2`, Jumper-Bypassable)**: 2 spatially separated LEDs (`Blue = +M`, `Red = -M`, both OFF = `Hold`) using PWM pulse width for continuous $|\tilde{M}_t|$ into 2 shrouded `BPW34` photodiodes, powered by a separate LDO and strobed outside ADC MAC sampling.

### C. Per-Cell Calibration (1-Hot 4-Pulse PI Trim — Fixes 1/16 Observability)
- Floating `Gate Caps` are **never** connected to an ADC directly.
- Every refresh frame (or calibration tick), `Arduino UNO Q` executes **4 sequential 1-hot calibration pulses** ($\Delta V_{in} = +50\,\text{mV}$ on row $i \in \{0..3\}$, other rows $0\,\text{mV}$):
  - All 4 TIA columns read simultaneously $\to$ **4 pulses measure all 16 cells individually**.
  - Compare measured cell output $V_{TIA,ij}$ against Digital Shadow target $V_{target,ij}$; update a **16-entry per-cell $V_{GS}$ trim LUT** using a clamped discrete **PI controller** (anti-windup integral clamp, no noisy D-term).
  - Independent `REF3020` voltage is also monitored on a spare ADC channel to detect reference drift.

---

## 3. Staged Hardware Roadmap & Quantitative Exit Gates

### Stage H0: UNO Q Pinout Audit, BOM Freeze & Single-Cell Bench (`hardware/`)
- Verify `Arduino UNO Q` native SPI clock rate, ADC resolution/channels, and GPIO count for 4-bit Mux address + chip selects (`DAC_IN`, `DAC_REF`).
- Draft `hardware/schematicSpec.md` with full pinout, power-rail decoupling, $V_{ref}$ buffer sizing, and BOM cost cap.
- Characterize 1 `ALD1106` (or binned `BSS138`) cell across $\Delta V_{in} \in [0, 100\,\text{mV}]$ and $V_{gate} \in [2.8, 5.0]\,\text{V}$ ($V_{GS} = V_{gate} - 2.048\,\text{V} \in [0.75, 2.95]\,\text{V}$).
- **Exit Gate**: Verified linear Deep Triode window ($\Delta V_{in} \in [0, 100\,\text{mV}]$ with $R^2 \ge 0.98$, nonlinearity $< 3\%$) and confirmed UNO Q pin budget.

### Stage H1: 1x4 Column + Source-Side TIA Bench Test
- Assemble 1 column (4 MOSFETs + 4x `100 nF` caps + 1x `OPA2340` TIA @ $V_{ref} = 2.048\,\text{V}$ + `TMUX1108`).
- **Oscilloscope Exit Gate**:
  - TIA inverting input stays within $2.048\,\text{V} \pm 2\,\text{mV}$ across full 4-row input sweep.
  - Gate Cap voltage droop $< 2\%$ over $T_{refresh} = 100\,\text{ms}$; measured $\Delta V_{inj} < 0.5\,\text{mV}$.
  - 4-input current summation linearity error $< 3\%$ RMS.

### Stage H2: Full 4x4 Weight-Stationary Crossbar + `Arduino UNO Q` Firmware
- Scale to 16 cells, 4 TIAs, 4-ch SPI DAC (`DAC7564`), refresh DAC + dual `TMUX1108`.
- Implement deterministic refresh, 1-hot 4-pulse per-cell PI trim LUT, and framed `USB-CDC` packet handler (`CRC-8`, `50 ms` timeout).
- **Exit Gate**: 16-cell MAC output error $< 5\%$ RMS (referenced to Digital Shadow ideal MAC) over a **60-minute thermal soak**.

### Stage H3: Dual-Controller HIL Integration & Tiled `D=16` Scaling
- Connect `Raspberry Pi` (`Stage S2`) to `Arduino UNO Q` (`Stage H2`).
- Measure exact tile-reload overhead for `D=16` (16 tiles) vs. weight-stationary `4x4` and log J/MAC and latency against Pi CPU baseline.
- **Exit Gate**: Inject controlled thermal drift on 1–2 MOSFETs across 5 trials; verify per-cell PI trim + FF replay + Clamped Advisory LLM restores Behavior Tree accuracy within $\le 5\%$ of pre-drift baseline, and verify watchdog triggers `SAFE_FALLBACK` when calibration is intentionally disabled.

---

## 4. Long-Term Hardware Evolution (Post-PoC)

- **Optical Global Modulation**: Replace electrical global scalar $M$ broadcast line with top-down optical modulation (LED/VCSEL + photosensitive gate/photodetector) to eliminate global-bus crosstalk and RC fan-out delay in large arrays.
- **Non-Volatile Synapses**: Migrate from volatile `100 nF` Gate Capacitors to ReRAM / PCM / Floating-Gate cells to eliminate refresh overhead.
