# Rung 4 — the spectrum arms

## Gates

G0 regression (arm L seed 0 through the generalised code): valid 2.38271 (rung 3: 2.38271), test 2.33961 (rung 3: 2.33961)  PASS
G1 untrained, zero readout = log2 27: PASS for every arm (the run aborts otherwise)
G2 mirror == crate spikes: PASS for every trained model (the run aborts otherwise)
G3 operator unit tests: run by `cargo test` before training

## Stage 1 — registered arms

| arm | g_in | valid | test | test SE | test spike rate | epoch 9→10 gain |
|---|---|---|---|---|---|---|
| L-s0 (rung 3) | 4.1812 | 2.3827 | 2.3396 | 0.0031 | 0.0879 | 0.0025 |
| L-s1 (rung 3) | 4.0882 | 2.3947 | 2.3534 | 0.0030 | 0.0916 | 0.0028 |
| L-s2 (rung 3) | 4.4575 | 2.3774 | 2.3346 | 0.0031 | 0.0864 | 0.0005 |
| D-s0 | 6.6042 | 2.4714 | 2.4252 | 0.0031 | 0.1092 | NOT CONVERGED (0.0031) |
| D-s1 | 6.5254 | 2.4566 | 2.4114 | 0.0030 | 0.1059 | 0.0027 |
| D-s2 | 6.6483 | 2.4621 | 2.4126 | 0.0031 | 0.1043 | NOT CONVERGED (0.0051) |
| R-s0 | 3.6224 | 2.2408 | 2.2069 | 0.0030 | 0.1305 | 0.0025 |
| R-s1 | 3.4370 | 2.2354 | 2.2046 | 0.0030 | 0.1306 | 0.0022 |
| R-s2 | 3.7514 | 2.2401 | 2.2093 | 0.0030 | 0.1258 | 0.0020 |
| G-s0 | 0.5652 | 2.6320 | 2.5825 | 0.0030 | 0.3356 | NOT CONVERGED (0.0066) |
| G-s1 | 0.5626 | 2.6952 | 2.6434 | 0.0029 | 0.3671 | NOT CONVERGED (0.0043) |
| G-s2 | 0.5268 | 2.6314 | 2.5746 | 0.0030 | 0.3344 | NOT CONVERGED (0.0053) |

| arm | 3-seed mean valid | 3-seed mean test | seed range | mean spike rate | difference from L | verdict |
|---|---|---|---|---|---|---|
| L (rung 3) | 2.3850 | 2.3425 | 0.0188 | 0.0886 | — | reference |
| D | 2.4634 | 2.4164 | 0.0138 | 0.1065 | +0.0739 | worse than log-spaced |
| R | 2.2388 | 2.2070 | 0.0047 | 0.1290 | -0.1356 | better than log-spaced |
| G | 2.6529 | 2.6002 | 0.0688 | 0.3457 | +0.2576 | worse than log-spaced |

Lowest 3-seed mean validation among D, R, G: R (2.2388; L 2.3850).
**Selection carried to rungs 5 and 6: arm R**

## Stage 2 — trained time constants (seed 0, descriptive)

| arm | valid | test | test spike rate | τ_m percentiles 5/25/50/75/95 | epoch 9→10 gain |
|---|---|---|---|---|---|
| Dtau-s0 | 2.0718 | 2.0519 | 0.0892 | 0.600 / 0.607 / 0.641 / 0.877 / 27.433 | 0.0036 |
| (D-s0, fixed) | | 2.4252 | | | |
| Ltau-s0 | 2.1591 | 2.1319 | 0.0937 | 0.600 / 0.604 / 0.700 / 47.019 / 342.305 | 0.0038 |
| (L-s0, fixed) | | 2.3396 | | | |

Seed-0 gap D − L: +0.0856. D-tau recovers +0.3733 of it (436%).

## Operations ledger (nJ per character)

| model | test BPC | spikes per step | registered | spike-driven readout |
|---|---|---|---|---|
| L (rung 3) | 2.3425 | 45.4 | 95.1 | 34.0 |
| D | 2.4164 | 54.5 | 99.3 | 38.4 |
| R | 2.2070 | 66.0 | 104.6 | 44.0 |
| G | 2.6002 | 177.0 | 162.7 | 104.8 |
| GRU-64 (rung 3) | 2.236 | — | 64.1 | — |
| GRU-128 (rung 3) | 2.018 | — | 238.8 | — |
| GRU-292 (rung 3) | 1.850 | — | 1191.3 | — |
