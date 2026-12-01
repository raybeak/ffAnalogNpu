# Schematic & Pinout Spec (`Stage H0` Deliverable)

Status: **Stub (Pre-H0 Characterization)**

## Target Topology
- Array: `4x4` unipolar N-MOSFET (`ALD1106` or binned `BSS138`, $V_{DS} \ge 0$ always)
- Gate Storage: `16x 100 nF` C0G/polypropylene film capacitors
- Analog Rail: $V_{DD,\text{analog}} = 5.0\,\text{V}$
- Reference: $V_{ref} = 2.048\,\text{V}$ (`REF3020` + unity buffer)
- Gate Voltage Sweep (Node-to-GND): $V_{gate} \in [2.8, 5.0]\,\text{V}$ ($V_{GS} = V_{gate} - V_{ref} \in [0.75, 2.95]\,\text{V}$)
- Drain Input Swing: $\Delta V_{in} \in [0, +100\,\text{mV}]$ around $V_{ref}$ ($V_{drain} \in [2.048, 2.148]\,\text{V}$)
- TIAs: `4x` Source-side (`OPA2340` / `OPA4320`), Virtual Ground at $2.048\,\text{V}$
- DACs: `DAC7564` (4-ch 12-bit SPI, row $V_{in}$) + refresh DAC
- Mux: `2x TMUX1108` (low-leakage, low-$Q_{inj}$)

## Pending H0 Measurements
- [ ] `Arduino UNO Q` SPI/ADC/GPIO pinout & voltage-limit audit
- [ ] Single-cell $I_D$ vs. $V_{GS}$ & $\Delta V_{DS}$ curve ($R^2 \ge 0.98$, nonlinearity $< 3\%$)
- [ ] $V_{ref}$ buffer sink current & decoupling check
