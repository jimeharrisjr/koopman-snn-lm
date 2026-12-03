# 10 — Rung 4: the spectrum arms, results

**Run:** 2026-12-02 21:35 to 2026-12-03 03:50 EST, Apple M5 Max. Protocol:
`docs/09-rung4-preregistration.md` (commit `701a856`, pushed before any
rung-4 code existed). Code: `src/spectrum.rs`, `src/snn.rs`,
`src/bin/rung4.rs` (commit `ed64f35`). Per-run table:
`results/rung4-arms.tsv`; generated summary: `results/rung4-results.md`;
training logs: `results/rung4-log-pair.txt`, `results/rung4-log-leg.txt`.

## Registered result

**The operator changes quality, and the resonator is selected.** At the
same size, parameter count and training budget, the three new arms land
0.39 BPC apart.

| arm | mean valid | mean test BPC | seed range | spike rate | difference from L | verdict |
|---|---|---|---|---|---|---|
| L — log-spaced (rung 3) | 2.3850 | 2.3425 | 0.0188 | 0.089 | — | reference |
| D — shared τ_m = 8 | 2.4634 | 2.4164 | 0.0138 | 0.107 | +0.0739 | worse |
| **R — resonator** | **2.2388** | **2.2070** | 0.0047 | 0.129 | **−0.1356** | **better** |
| G — Legendre | 2.6529 | 2.6002 | 0.0688 | 0.346 | +0.2576 | worse |

All three differ from log-spaced by the registered rule (|difference| >
0.01 and > the larger of the arm's seed range and 0.0188).

**Selection carried to rungs 5 and 6: arm R**, the lowest mean validation
BPC and better than log-spaced on test by the rule.

The resonator's 2.207 is below the 64-unit GRU's 2.236, in all three
seeds (2.2069, 2.2046, 2.2093). It is the first SNN in this project to
pass a GRU on quality. It does not pass it on registered cost (below).

## Gates

- **G0 passed.** The generalised code on arm L seed 0 gave validation
  2.38271 and test 2.33961, rung 3's values exactly.
- **G1 passed** for all twelve models (4.7549 untrained).
- **G2 passed** for all twelve trained models: mirror and crate emit
  identical spikes.
- **G3 passed** (`cargo test`, before training).

## Per-seed results

| run | g_in | valid | test | SE | spike rate | epoch 9→10 gain |
|---|---|---|---|---|---|---|
| L-s0 (rung 3) | 4.181 | 2.3827 | 2.3396 | 0.0031 | 0.0879 | 0.0025 |
| L-s1 (rung 3) | 4.088 | 2.3947 | 2.3534 | 0.0030 | 0.0916 | 0.0028 |
| L-s2 (rung 3) | 4.458 | 2.3774 | 2.3346 | 0.0031 | 0.0864 | 0.0005 |
| D-s0 | 6.604 | 2.4714 | 2.4252 | 0.0031 | 0.1092 | 0.0031 |
| D-s1 | 6.525 | 2.4566 | 2.4114 | 0.0030 | 0.1059 | 0.0027 |
| D-s2 | 6.648 | 2.4621 | 2.4126 | 0.0031 | 0.1043 | 0.0051 |
| R-s0 | 3.622 | 2.2408 | 2.2069 | 0.0030 | 0.1305 | 0.0025 |
| R-s1 | 3.437 | 2.2354 | 2.2046 | 0.0030 | 0.1306 | 0.0022 |
| R-s2 | 3.751 | 2.2401 | 2.2093 | 0.0030 | 0.1258 | 0.0020 |
| G-s0 | 0.565 | 2.6320 | 2.5825 | 0.0030 | 0.3356 | 0.0066 |
| G-s1 | 0.563 | 2.6952 | 2.6434 | 0.0029 | 0.3671 | 0.0043 |
| G-s2 | 0.527 | 2.6314 | 2.5746 | 0.0030 | 0.3344 | 0.0053 |

By rung 3's convergence criterion (last-epoch gain above 0.003), D-s0,
D-s2 and all three Legendre runs had not finished improving at epoch 10.
The gains are far smaller than the differences between arms.

## Stage 2 — trained time constants (seed 0, descriptive)

| run | valid | test | spike rate | τ_m percentiles 5 / 25 / 50 / 75 / 95 | fixed-τ test |
|---|---|---|---|---|---|
| D-τ | 2.0718 | **2.0519** | 0.0892 | 0.600 / 0.607 / 0.641 / 0.877 / 27.4 | 2.4252 |
| L-τ | 2.1591 | **2.1319** | 0.0937 | 0.600 / 0.604 / 0.700 / 47.0 / 342 | 2.3396 |

Training `log τ_m` improved both arms by far more than any fixed
spectrum did: 0.373 BPC for D and 0.208 for L. D-τ at 2.052 is the best
SNN result in the project, 0.155 better than the resonator and 0.184
better than GRU-64.

Training did not find the log-spaced spectrum. It drove most neurons to
the **lower clamp**: the 5th percentile is exactly 0.600 in both runs and
the median is 0.64–0.70, a membrane that forgets within one character.
A minority kept or grew long time constants (D-τ's 95th percentile is
27; L-τ's is 342). The learned spectrum is bimodal: mostly near-memoryless
units, with a slow tail.

Both runs' last-epoch gains (0.0036, 0.0038) are above the convergence
threshold, and the lower clamp is binding, so neither number is a
settled optimum.

## Operations ledger

nJ per character, 4.5 pJ per multiply-accumulate and 0.9 pJ per addition.

| model | test BPC | spikes per step | registered | spike-driven readout |
|---|---|---|---|---|
| L (rung 3) | 2.3425 | 45.4 | 95.1 | 34.0 |
| D | 2.4164 | 54.5 | 99.3 | 38.4 |
| R | 2.2070 | 66.0 | 104.6 | 44.0 |
| G | 2.6002 | 177.0 | 162.7 | 104.8 |
| GRU-64 | 2.236 | — | 64.1 | — |
| GRU-128 | 2.018 | — | 238.8 | — |
| GRU-292 | 1.850 | — | 1,191.3 | — |

- **Registered count:** R is 0.029 BPC better than GRU-64 at 1.63 times
  its cost. Interpolating the GRU points on log cost gives about 2.155 at
  R's 104.6 nJ, so R is still about 0.05 BPC behind the GRU frontier. The
  goal, quality per operation, is **not met** on the registered count.
- **Spike-driven count:** R is better than GRU-64 on both axes (2.207 at
  44.0 nJ against 2.236 at 64.1 nJ). Rung 3's measurement showed a CPU
  does not pay this count, so it is a statement about hardware that
  charges per spike, not about anything measured here.
- Arm G's operator is charged as block-diagonal (8 per state variable);
  the crate applies it as a dense 512×512 product.
- Stage 2 is outside the registered ledger. For orientation only: D-τ
  has arm D's operation structure and 45.7 spikes per step, so about
  95 nJ registered, where the interpolated GRU frontier is about 2.17.
  One seed at 2.052 would sit ahead of that frontier.

## Predictions, scored

| Prediction | Outcome |
|---|---|
| D worse than log-spaced by 0.02–0.15 | Hit — +0.074 |
| R shows no measurable difference (within 0.03) | **Miss** — 0.136 better |
| G worse by more than 0.03 | Hit — +0.258 |
| No arm beats log-spaced; log-spaced carried forward | **Miss** — R selected |
| D-τ recovers at least half the D–L gap | Hit — it recovered 4.4 times the gap and passed L |
| D-τ's τ_m spreads over a factor of 8 (5th–95th) | Hit in the letter (46×), but not as imagined: the spread is a pile at the clamp plus a slow tail, not a recovered log-spaced grid |
| L-τ moves less than 0.02 from L | **Miss** — 0.208 better |
| Seed range below 0.03 in every arm | **Miss** — G 0.069; D and R are 0.014 and 0.005 |
| Spike rate 0.03–0.2 in every arm | **Miss** — G 0.33–0.37 |
| No arm reaches GRU-64's 2.236 | **Miss** — R 2.207 |

Six of ten missed. Every miss on the pair arms was in the direction of
the SNN being better than predicted.

## What it means

- **The operator is not a detail.** Rung 3 treated the linear dynamics
  as a fixed design choice. Changing only that, with every weight count
  and training setting held, moved test BPC from 2.60 to 2.21, and
  training it moved 2.43 to 2.05. This is the part of the model the
  Koopman formulation owns, and it is where the quality was.
- **The log-spaced design rationale is not supported.** The idea was
  that a spread of long intrinsic time constants gives the layer memory.
  Trained time constants went the other way: most neurons became fast,
  and the recurrent weights carry the context. Arm D being worse than L
  is consistent with this too, since L contains fast neurons and D has
  none faster than 8.
- **Why the resonator wins is not established.** Arm R differs from L in
  two ways: it rotates, and it has no synaptic filter, so input reaches
  the membrane in the same step. The pre-registration noted the second
  difference in a parenthesis and did not control for it. Given stage 2,
  the faster response may explain some or all of R's gain. An arm with
  R's coupling and no rotation would separate the two; it was not run.
- **The Legendre operator fails as dropped in.** With every coefficient a
  thresholded neuron, the calibration gave a rate of 0.1 at
  initialisation but training settled at 0.34, and quality is the worst
  of any trained model. As predicted, resetting the coefficients destroys
  the memory the operator is built to hold. This says nothing about a
  Legendre memory read out by separate spiking neurons.
- **The goal is closer but not reached.** On the registered count the
  selected arm is 0.05 BPC behind the GRU frontier, against 0.19 for
  rung 3's model at its cost. The stage 2 result suggests the frontier
  can be crossed, on one seed and outside the registered comparison.

## Limits of this result

- Stage 2 is one seed each, descriptive, and selects nothing. Its lower
  clamp (τ_m ≥ 0.6) was a registered guess and it binds for more than a
  quarter of neurons; the result depends on it.
- D-τ and L-τ train 512 more parameters than the fixed arms (290,331
  against 289,819).
- No per-arm tuning, as registered. Arms G and D had not converged, and
  G might train better at another learning rate or calibration target.
- The resonator's periods and decays are one fixed draw (the registered
  shuffle). No other assignment was tried.
- Arm R's energy has not been measured. As registered, that measurement
  is owed before any cost claim is made for it.
- One corpus, 10 M characters, one size.

## Deviations from the registration

- **The Legendre chain started alongside G0, not after it.** The two
  chains (pair arms; Legendre arms) were launched together, so three
  Legendre epochs had run before G0 reported. G0 then passed, so no
  result depended on a failed gate.
- **Two chains of 12 threads ran concurrently** on 18 cores for the
  first 4.5 hours. The registration says 12 threads and did not say
  runs would overlap. Thread count does not affect results (G0
  reproduced rung 3 bit for bit while sharing the machine); it does
  inflate the recorded wall-clock times.
- **Run time** was 6.3 hours against the estimated seven; Legendre runs
  took 1.8–2.5 hours each against the estimated one.
- **The synthetic pilot** (`src/bin/pilot4.rs`) was run as permitted and
  fixed no hyperparameter. To record: the resonator already looked
  better than log-spaced on the synthetic source, before the corpus run.
- **`rung4.rs` appends an `L-check-s0` row** (the G0 run) to the table;
  the registered L numbers remain rung 3's.
- Trained weights are in `models/rung4/` locally (27 MB) and are not
  committed; training is deterministic and G0 shows it reproduces.
