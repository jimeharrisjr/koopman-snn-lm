# Rung 4 controls

## Gates

G0 regression (D-tau seed 2 through the extended code): valid 2.06620 (recorded 2.06620), test 2.04132 (recorded 2.04132)  PASS
G1, G2: PASS for every run (the run aborts otherwise). G5: `cargo test` before training.

## Per-seed results

| run | g_in | valid | test | test SE | spike rate | epoch 9→10 gain |
|---|---|---|---|---|---|---|
| F-s0 | 1.2228 | 2.0798 | 2.0591 | 0.0030 | 0.1179 | 0.0025 |
| F-s1 | 1.2071 | 2.1298 | 2.1026 | 0.0030 | 0.1345 | 0.0018 |
| F-s2 | 1.2176 | 2.1118 | 2.0856 | 0.0030 | 0.1303 | 0.0023 |
| T-s0 | 1.3756 | 2.0621 | 2.0394 | 0.0030 | 0.0808 | 0.0011 |
| T-s1 | 1.3577 | 2.0685 | 2.0429 | 0.0030 | 0.0835 | 0.0016 |
| T-s2 | 1.3827 | 2.0607 | 2.0427 | 0.0030 | 0.0818 | 0.0025 |
| Z-s0 | 3.7466 | 2.2971 | 2.2610 | 0.0030 | 0.1008 | 0.0040 (not converged) |
| Z-s1 | 3.6318 | 2.2981 | 2.2601 | 0.0030 | 0.0992 | 0.0037 (not converged) |
| Z-s2 | 3.9702 | 2.2892 | 2.2531 | 0.0030 | 0.0954 | 0.0040 (not converged) |
| E-s0 | 6.4160 | 2.0568 | 2.0313 | 0.0030 | 0.0916 | 0.0020 |
| E-s1 | 6.3402 | 2.0593 | 2.0365 | 0.0030 | 0.0955 | 0.0042 (not converged) |
| E-s2 | 6.4616 | 2.0553 | 2.0295 | 0.0030 | 0.0969 | 0.0029 |

## Registered comparisons

| arm | mean valid | mean test | seed range | spike rate | comparison |
|---|---|---|---|---|---|
| F | 2.1071 | 2.0825 | 0.0435 | 0.1276 | +0.0367 against D-tau: no measurable difference |
| T | 2.0638 | 2.0416 | 0.0035 | 0.0820 | -0.0042 against D-tau: no measurable difference |
| Z | 2.2948 | 2.2581 | 0.0079 | 0.0985 | +0.0511 against R: worse; -0.0844 against L: better |
| E | 2.0571 | 2.0324 | 0.0070 | 0.0947 | -0.0134 against D-tau: better |
| D-tau (reference) | 2.0710 | 2.0458 | 0.0105 | 0.0883 | |
| R (reference) | 2.2388 | 2.2070 | 0.0047 | 0.1290 | |
| L (reference) | 2.3850 | 2.3425 | 0.0188 | 0.0886 | |

## Arm E — trained time constants (τ_s = 0.25, clamp 0.3)

| run | τ_m percentiles 5 / 25 / 50 / 75 / 95 | within 1% of lower clamp | within 1% of upper clamp |
|---|---|---|---|
| E-s0 | 0.479 / 0.657 / 0.817 / 1.081 / 15.346 | 0.004 | 0.000 |
| E-s1 | 0.498 / 0.652 / 0.810 / 1.048 / 26.550 | 0.000 | 0.000 |
| E-s2 | 0.468 / 0.643 / 0.792 / 1.023 / 15.201 | 0.000 | 0.000 |
| transplanted spectrum (arm T) | 0.600 / 0.607 / 0.641 / 0.877 / 27.433 | | |

## Operations ledger (nJ per character)

| model | test BPC | spikes per step | registered | spike-driven readout |
|---|---|---|---|---|
| F | 2.0825 | 65.3 | 104.3 | 43.7 |
| T | 2.0416 | 42.0 | 93.5 | 32.4 |
| Z | 2.2581 | 50.4 | 97.4 | 36.4 |
| Z as a one-state neuron | 2.2581 | 50.4 | 90.5 | 29.5 |
| E | 2.0324 | 48.5 | 96.5 | 35.5 |
| D-tau | 2.0458 | 45.2 | 95.0 | 33.9 |
| GRU-64 (rung 3) | 2.236 | — | 64.1 | — |
| GRU-128 (rung 3) | 2.018 | — | 238.8 | — |
