# Rung 5 and the 1024-neuron schedule check

G0 regression (E seed 0 at N = 256 through the rung 5 binary): valid 2.20076 (recorded 2.20076), test 2.17227 (recorded 2.17227)  PASS

## Part A — per-seed results

| run | valid | test | test SE | spike rate | last-epoch gain |
|---|---|---|---|---|---|
| E256-s0 | 2.2008 | 2.1723 | 0.0030 | 0.1675 | 0.0026 |
| E256-s1 | 2.1952 | 2.1725 | 0.0031 | 0.1671 | 0.0043 (not converged) |
| E256-s2 | 2.1971 | 2.1660 | 0.0030 | 0.1663 | 0.0038 (not converged) |
| A256-s0 | 2.2178 | 2.1891 | 0.0030 | 0.1506 | 0.0015 |
| A256-s1 | 2.2185 | 2.1895 | 0.0031 | 0.1509 | 0.0032 (not converged) |
| A256-s2 | 2.2231 | 2.1859 | 0.0031 | 0.1465 | 0.0020 |
| E512-s0 | 2.0568 | 2.0313 | 0.0030 | 0.0916 | 0.0020 |
| E512-s1 | 2.0593 | 2.0365 | 0.0030 | 0.0955 | 0.0042 (not converged) |
| E512-s2 | 2.0553 | 2.0295 | 0.0030 | 0.0969 | 0.0029 |
| A512-s0 | 2.0530 | 2.0265 | 0.0030 | 0.0818 | 0.0026 |
| A512-s1 | 2.0541 | 2.0257 | 0.0030 | 0.0826 | 0.0033 (not converged) |
| A512-s2 | 2.0499 | 2.0264 | 0.0030 | 0.0822 | 0.0034 (not converged) |

## Part A — registered statistics

| N | arm | mean valid | mean test | seed range | spike rate | ledger nJ | GRU nJ at equal BPC | mean ratio | conservative ratio | margin (≤ 0.5) |
|---|---|---|---|---|---|---|---|---|---|---|
| 256 | E | 2.1977 | 2.1703 | 0.0065 | 0.1670 | 46.9 | 95.2 | 0.493 | 0.510 | not met |
| 256 | A | 2.2198 | 2.1882 | 0.0036 | 0.1493 | 45.9 | 85.5 | 0.537 | 0.552 | not met |
| 512 | E | 2.0571 | 2.0324 | 0.0070 | 0.0947 | 96.5 | 218.5 | 0.442 | 0.465 | met |
| 512 | A | 2.0524 | 2.0262 | 0.0008 | 0.0822 | 93.6 | 226.8 | 0.413 | 0.425 | met |

## Part A — the rung's test

N = 256: E 2.1703, A 2.1882; A better by -0.0179; larger seed range 0.0065. A is worse than E by the rule.
N = 512: E 2.0324, A 2.0262; A better by +0.0062; larger seed range 0.0070. A does not differ from E by the rule.

Rung 5 does NOT pass: the gain is inside the seed band at one size or both.

## Part A — learned time constants (arm A)

A256-s0: median τ_m over all characters and neurons 1.709; per neuron, largest ÷ smallest τ_m across characters: percentiles 5/25/50/75/95 = 182.310 / 756.187 / 1662.636 / 1699.385 / 1706.667; share at the lower clamp 0.044.
  Median τ_m by character, shortest first: _ 1.03, a 1.38, f 1.42, c 1.44, b 1.49, j 1.55, p 1.55, u 1.57, o 1.58, i 1.68, s 1.69, r 1.69, w 1.70, h 1.74, t 1.76, m 1.79, e 1.82, q 1.84, n 1.87, v 1.95, l 1.96, d 2.01, g 2.02, y 2.22, k 2.22, z 2.54, x 2.65

A256-s1: median τ_m over all characters and neurons 1.708; per neuron, largest ÷ smallest τ_m across characters: percentiles 5/25/50/75/95 = 127.292 / 793.208 / 1645.470 / 1697.040 / 1706.629; share at the lower clamp 0.041.
  Median τ_m by character, shortest first: _ 1.12, j 1.26, p 1.30, w 1.35, o 1.42, i 1.43, f 1.47, a 1.50, c 1.59, t 1.62, e 1.73, b 1.74, r 1.78, m 1.80, s 1.86, n 1.87, u 1.87, v 1.88, d 1.89, h 1.92, y 2.06, l 2.12, x 2.23, k 2.28, g 2.40, z 2.43, q 2.96

A256-s2: median τ_m over all characters and neurons 1.670; per neuron, largest ÷ smallest τ_m across characters: percentiles 5/25/50/75/95 = 296.500 / 902.968 / 1606.539 / 1698.976 / 1706.410; share at the lower clamp 0.045.
  Median τ_m by character, shortest first: _ 1.05, w 1.36, i 1.41, t 1.47, f 1.49, c 1.49, o 1.51, b 1.58, p 1.59, e 1.60, a 1.61, j 1.61, s 1.65, h 1.67, k 1.71, m 1.74, l 1.81, n 1.82, u 1.84, q 1.88, g 1.93, r 1.97, d 2.01, y 2.03, z 2.48, x 2.61, v 2.71

A512-s0: median τ_m over all characters and neurons 2.274; per neuron, largest ÷ smallest τ_m across characters: percentiles 5/25/50/75/95 = 91.858 / 279.216 / 757.270 / 1434.038 / 1685.975; share at the lower clamp 0.013.
  Median τ_m by character, shortest first: _ 1.40, a 1.86, e 1.94, i 1.96, p 1.98, o 2.00, c 2.04, r 2.05, t 2.08, w 2.13, m 2.15, f 2.16, b 2.17, s 2.22, n 2.32, d 2.34, u 2.35, l 2.51, h 2.55, g 2.78, x 2.85, v 3.04, k 3.17, j 3.32, z 3.35, y 3.47, q 4.09

A512-s1: median τ_m over all characters and neurons 2.322; per neuron, largest ÷ smallest τ_m across characters: percentiles 5/25/50/75/95 = 73.761 / 272.604 / 650.218 / 1327.664 / 1691.424; share at the lower clamp 0.014.
  Median τ_m by character, shortest first: _ 1.40, a 1.73, i 1.87, e 1.97, f 2.03, o 2.05, w 2.08, t 2.09, r 2.24, h 2.24, m 2.25, c 2.27, s 2.29, p 2.33, n 2.33, b 2.39, d 2.47, u 2.53, l 2.74, g 2.78, v 2.81, z 2.86, j 2.88, y 2.91, q 3.07, k 3.09, x 3.95

A512-s2: median τ_m over all characters and neurons 2.246; per neuron, largest ÷ smallest τ_m across characters: percentiles 5/25/50/75/95 = 67.088 / 245.860 / 613.330 / 1321.544 / 1692.136; share at the lower clamp 0.015.
  Median τ_m by character, shortest first: _ 1.35, a 1.76, i 1.86, t 1.95, o 1.96, c 2.03, s 2.06, w 2.08, b 2.08, r 2.09, e 2.11, n 2.12, m 2.22, p 2.24, f 2.26, h 2.29, u 2.34, l 2.43, d 2.49, k 2.79, g 2.80, v 2.82, y 2.93, z 3.40, x 3.55, j 3.68, q 3.86

## Part B — N = 1024, seed 0, 20 epochs

| run | valid | test | spike rate | last-epoch gain | ledger nJ | GRU nJ at equal BPC | ratio |
|---|---|---|---|---|---|---|---|
| 10 epochs (docs/20) | 1.9921 | 1.9695 | 0.0497 | 0.0032 | 195.3 | 378.6 | 0.516 |
| 20 epochs | 1.9662 | 1.9451 | 0.0498 | 0.0004 | 195.4 | 478.2 | 0.409 |

20 epochs is lower by +0.0244 (threshold 0.011): under-trained by the rule.
