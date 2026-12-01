# Depth & Axis Probe Findings (`ffAnalogNpu`)

Recorded observed runs from `python -m ffAnalogNpu.core.depthProbe` (`seed = 42`, `best-epoch = true`, `clip = true`, `epochs = 6` for `BP/S1/S2`, `12` for `S3`).

---

## 1. `L = 256` Extreme Depth (`dataset = cluster`, `--no-analog`)

### A. Crop Ratio `raw=8, prev=4, compute=4` (Original ~67% / Prev-Feat ~33% of skip)

`model;bestAcc;bestEpoch;bestMinRank;finalAcc;finalMinRank;elapsedMs`

- `BP`;`0.2583`;`1/6`;`0.000`;`0.2583`;`0.000`;`4987.00`
- `S1_cropOff`;`0.9750`;`5/6`;`1.017`;`0.9750`;`1.106`;`14839.80`
- `S1_cropOn`;`0.9500`;`2/6`;`9.101`;`0.9000`;`7.990`;`13196.42`
- `S2_dopamine`;`0.9500`;`4/6`;`9.971`;`0.9417`;`9.921`;`19341.08`
- `S3_perturb`;`0.8333`;`9/12`;`8.492`;`0.8250`;`8.199`;`40131.14`

### B. Comparison vs. Default `raw=2, prev=2, compute=12` (`L = 256`)

- **`S1_cropOff`**: Collapses to near Rank-1 (`bestMinRank = 1.017`) at 256 layers (accuracy relies on early-layer goodness sum).
- **`S1_cropOn`**: Prevents rank collapse (`5.113` at `2/2/12`; `9.101` at `8/4/4`). Under `compute = 4` (`1 neuron/class`), `S1_cropOn` slightly overfits late epochs (`0.9500 -> 0.9000`).
- **`S2_dopamine`**: Outperforms `S1_cropOn` at `8/4/4` (`finalAcc 0.9417` vs `0.9000`) and achieves the highest representation diversity (`bestMinRank = 9.971`), showing that continuous dopamine gating + `depthLogScale` stabilizes narrow (`compute = 4`) layers across 256 layers.
- **`S3_perturb`**: Shrinking compute rows from `12 -> 4` under `8/4/4` cuts 2-point perturbation variance, lifting `L=256` performance from `0.7750` (`minRank 2.290`) to **`0.8333`** (`minRank 8.492`).

---

## 2. Nonlinear, Drift & Analog-Twin Spot Checks (`L = 4`, `seed = 42`)

- **Nonlinear `spiral` (`crop 2/2/12`, `6 epochs`)**: `BP 0.3833` (`final 0.3000`); `S1_cropOff 0.2917`; **`S1_cropOn 0.4750`** (`final 0.3833`); `S2_dopamine 0.4000`; `S3_perturb 0.2833`.
- **`drift` (`subgroup_drift` @ `step=220`, `crop 2/2/12`)**: `BP 0.9583` (`final 0.8833`); `S1_cropOff 0.9750`; `S1_cropOn 0.9667`; `S2_dopamine 0.9250` (`Rank 9.973`); `S3_perturb 0.8083`.
- **Analog 8-bit ADC + 10% $V_{th}$ Mismatch (`cluster`, `crop 4/4/8`)**: `BP 0.9083` (`final 0.8500`); `S1_cropOff 0.9833` (`Rank 4.746`); **`S1_cropOn 0.9833`** (`Rank 7.454`); `S2_dopamine 0.9000` (`Rank 11.293`); `S3_perturb 0.6000` (`Rank 9.403`).
