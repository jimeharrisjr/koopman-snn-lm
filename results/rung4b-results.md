# Rung 4 addendum — trained time constants

## Gates

G0 regression (D-tau seed 0 through the extended code): valid 2.07181 (rung 4: 2.07181), test 2.05186 (rung 4: 2.05186)  PASS
G1, G2: PASS for every run (the run aborts otherwise). G4: `cargo test` before training.

## Per-seed results

| run | g_in | valid | test | test SE | spike rate | epoch 9→10 gain |
|---|---|---|---|---|---|---|
| R-s0 | 3.6224 | 2.2408 | 2.2069 | 0.0030 | 0.1305 | 0.0025 |
| R-s1 | 3.4370 | 2.2354 | 2.2046 | 0.0030 | 0.1306 | 0.0022 |
| R-s2 | 3.7514 | 2.2401 | 2.2093 | 0.0030 | 0.1258 | 0.0020 |
| Dtau-s0 | 6.6042 | 2.0718 | 2.0519 | 0.0030 | 0.0892 | 0.0036 (not converged) |
| Dtau-s1 | 6.5254 | 2.0751 | 2.0442 | 0.0030 | 0.0888 | 0.0027 |
| Dtau-s2 | 6.6483 | 2.0662 | 2.0413 | 0.0030 | 0.0869 | 0.0006 |
| Ltau-s0 | 4.1812 | 2.1591 | 2.1319 | 0.0031 | 0.0937 | 0.0038 (not converged) |
| Ltau-s1 | 4.0882 | 2.1658 | 2.1363 | 0.0030 | 0.0973 | 0.0014 |
| Ltau-s2 | 4.4575 | 2.1446 | 2.1143 | 0.0030 | 0.0922 | 0.0026 |
| Rtau-s0 | 3.6224 | 2.0592 | 2.0386 | 0.0030 | 0.1176 | 0.0043 (not converged) |
| Rtau-s1 | 3.4370 | 2.0666 | 2.0401 | 0.0030 | 0.1191 | 0.0016 |
| Rtau-s2 | 3.7514 | 2.0680 | 2.0447 | 0.0030 | 0.1177 | 0.0025 |

## Registered outcome

| arm | mean valid | mean test | seed range | fresh-seed (1, 2) mean test | spike rate | difference from R | verdict |
|---|---|---|---|---|---|---|---|
| R (fixed) | 2.2388 | 2.2070 | 0.0047 | 2.2070 | 0.1290 | — | reference |
| D-tau | 2.0710 | 2.0458 | 0.0105 | 2.0428 | 0.0883 | -0.1612 | better than R |
| L-tau | 2.1565 | 2.1275 | 0.0220 | 2.1253 | 0.0944 | -0.0795 | better than R |
| R-tau | 2.0646 | 2.0411 | 0.0060 | 2.0424 | 0.1181 | -0.1658 | better than R |

Lowest 3-seed mean validation among the trained arms: R-tau (2.0646; R 2.2388).
**Selection carried to rungs 5 and 6: R-tau**

## Trained operator parameters

| run | τ percentiles 5 / 25 / 50 / 75 / 95 | within 1% of lower clamp | within 1% of upper clamp |
|---|---|---|---|
| Dtau-s0 | 0.600 / 0.607 / 0.641 / 0.877 / 27.433 | 0.236 | 0.000 |
| Dtau-s1 | 0.600 / 0.607 / 0.641 / 0.889 / 27.937 | 0.234 | 0.000 |
| Dtau-s2 | 0.600 / 0.607 / 0.634 / 0.854 / 25.198 | 0.240 | 0.000 |
| Ltau-s0 | 0.600 / 0.604 / 0.700 / 47.019 / 342.305 | 0.316 | 0.000 |
| Ltau-s1 | 0.600 / 0.603 / 0.735 / 55.967 / 343.505 | 0.330 | 0.000 |
| Ltau-s2 | 0.600 / 0.604 / 0.706 / 41.264 / 271.379 | 0.318 | 0.000 |
| Rtau-s0 | 0.779 / 1.053 / 1.348 / 1.921 / 29.219 | 0.000 | 0.000 |
| Rtau-s1 | 0.822 / 1.065 / 1.349 / 1.977 / 50.647 | 0.000 | 0.000 |
| Rtau-s2 | 0.803 / 1.088 / 1.391 / 1.900 / 68.899 | 0.000 | 0.000 |

| run | period 2π/ω percentiles 5 / 25 / 50 / 75 / 95 | ω = 0 | ω = π | period beyond 64 or ω = 0 | median abs change in ω |
|---|---|---|---|---|---|
| Rtau-s0 | 2.432 / 4.342 / 7.379 / 12.336 / inf | 0.059 | 0.010 | 0.061 | 0.227 |
| Rtau-s1 | 2.404 / 4.232 / 6.951 / 12.522 / inf | 0.068 | 0.008 | 0.070 | 0.230 |
| Rtau-s2 | 2.417 / 4.238 / 7.194 / 12.217 / inf | 0.068 | 0.012 | 0.070 | 0.218 |

## Operations ledger (nJ per character)

| model | test BPC | spikes per step | registered | spike-driven readout | GRU frontier at registered cost | position |
|---|---|---|---|---|---|---|
| R (fixed, rung 4) | 2.2070 | 66.0 | 104.6 | 44.0 | 2.155 | behind |
| D-tau | 2.0458 | 45.2 | 95.0 | 33.9 | 2.171 | ahead |
| L-tau | 2.1275 | 48.3 | 96.5 | 35.4 | 2.168 | ahead |
| R-tau | 2.0411 | 60.5 | 102.1 | 41.3 | 2.159 | ahead |
| GRU-64 (rung 3) | 2.236 | — | 64.1 | — | | |
| GRU-128 (rung 3) | 2.018 | — | 238.8 | — | | |
