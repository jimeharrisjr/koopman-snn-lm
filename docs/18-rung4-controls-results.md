# 18 — Rung 4 controls: results

**Run:** 2026-12-03 21:29 to 2026-12-04 01:46 EST, Apple M5 Max. Protocol:
`docs/16-rung4-controls-preregistration.md` (commit `5d1d8c5`, pushed
before the control code existed). Code: `src/snn.rs`, `src/bin/rung4c.rs`
(commit `0a4a91f`). Per-run table: `results/rung4c-arms.tsv`; generated
summary: `results/rung4c-results.md`; training logs:
`results/rung4c-log-a.txt`, `results/rung4c-log-b.txt`.

## Registered result

Four control arms, three seeds each, same size and training budget as
every other rung 4 arm.

| arm | what it is | mean valid | mean test BPC | seed range | spike rate | registered comparison |
|---|---|---|---|---|---|---|
| F | LIF, every τ_m fixed at 0.6 | 2.1071 | 2.0825 | 0.0435 | 0.128 | +0.0367 against D-τ: **no measurable difference** |
| T | LIF, D-τ seed 0's trained τ_m held fixed | 2.0638 | 2.0416 | 0.0035 | 0.082 | −0.0042 against D-τ: **no measurable difference** |
| Z | resonator blocks with ω = 0 | 2.2948 | 2.2581 | 0.0079 | 0.099 | +0.0511 against R: **worse**; −0.0844 against L: **better** |
| E | D-τ with τ_s = 0.25, lower clamp 0.3 | 2.0571 | 2.0324 | 0.0070 | 0.095 | −0.0134 against D-τ: **better** |
| D-τ (reference) | trained LIF | 2.0710 | 2.0458 | 0.0105 | 0.088 | |
| R (reference) | fixed resonator | 2.2388 | 2.2070 | 0.0047 | 0.129 | |
| L (reference) | log-spaced LIF | 2.3850 | 2.3425 | 0.0188 | 0.089 | |

The rule, as registered: two arms differ when the difference of their
3-seed mean test BPC exceeds both 0.01 and the larger of the two seed
ranges.

**Flag to the owner, as registered: arm E is better than D-τ.** The
registration says nothing is re-selected on this result, and nothing has
been. The trained LIF arm as selected (τ_s = 1, clamp 0.6) remains the
operator recorded for rungs 5 and 6 until the owner says otherwise.

## Gates

- **G0 passed.** D-τ seed 2 re-run through the extended code gave
  validation 2.06620 and test 2.04132, the recorded values.
- **G1 passed** for all thirteen runs.
- **G2 passed** for all thirteen trained models: mirror and crate emit
  identical spikes.
- **G5 passed** (`cargo test`, before training).

## Per-seed results

| run | g_in | valid | test | SE | spike rate | epoch 9→10 gain |
|---|---|---|---|---|---|---|
| F-s0 | 1.223 | 2.0798 | 2.0591 | 0.0030 | 0.1179 | 0.0025 |
| F-s1 | 1.207 | 2.1298 | 2.1026 | 0.0030 | 0.1345 | 0.0018 |
| F-s2 | 1.218 | 2.1118 | 2.0856 | 0.0030 | 0.1303 | 0.0023 |
| T-s0 | 1.376 | 2.0621 | 2.0394 | 0.0030 | 0.0808 | 0.0011 |
| T-s1 | 1.358 | 2.0685 | 2.0429 | 0.0030 | 0.0835 | 0.0016 |
| T-s2 | 1.383 | 2.0607 | 2.0427 | 0.0030 | 0.0818 | 0.0025 |
| Z-s0 | 3.747 | 2.2971 | 2.2610 | 0.0030 | 0.1008 | 0.0040 |
| Z-s1 | 3.632 | 2.2981 | 2.2601 | 0.0030 | 0.0992 | 0.0037 |
| Z-s2 | 3.970 | 2.2892 | 2.2531 | 0.0030 | 0.0954 | 0.0040 |
| E-s0 | 6.416 | 2.0568 | 2.0313 | 0.0030 | 0.0916 | 0.0020 |
| E-s1 | 6.340 | 2.0593 | 2.0365 | 0.0030 | 0.0955 | 0.0042 |
| E-s2 | 6.462 | 2.0553 | 2.0295 | 0.0030 | 0.0969 | 0.0029 |

By rung 3's convergence criterion (last-epoch gain above 0.003), the
three Z runs and E-s1 had not finished improving at epoch 10.

## Arm E — learned time constants

| run | τ_m percentiles 5 / 25 / 50 / 75 / 95 | within 1% of the 0.3 clamp | within 1% of the upper clamp |
|---|---|---|---|
| E-s0 | 0.479 / 0.657 / 0.817 / 1.081 / 15.3 | 0.4% | 0 |
| E-s1 | 0.498 / 0.652 / 0.810 / 1.048 / 26.6 | 0 | 0 |
| E-s2 | 0.468 / 0.643 / 0.792 / 1.023 / 15.2 | 0 | 0 |
| D-τ seed 0, for comparison (also arm T's spectrum) | 0.600 / 0.607 / 0.641 / 0.877 / 27.4 | 23–33% at its 0.6 clamp | |

## Operations ledger

nJ per character, 4.5 pJ per multiply-accumulate and 0.9 pJ per
addition. The frontier is BPC linear in log cost between GRU-64 and
GRU-128, with the registered ±0.01 band.

| model | test BPC | spikes per step | registered | frontier BPC at that cost | position | spike-driven readout |
|---|---|---|---|---|---|---|
| F | 2.0825 | 65.3 | 104.3 | 2.155 | ahead by 0.073 | 43.7 |
| T | 2.0416 | 42.0 | 93.5 | 2.173 | ahead by 0.132 | 32.4 |
| Z | 2.2581 | 50.4 | 97.4 | 2.167 | behind by 0.091 | 36.4 |
| Z as a one-state neuron | 2.2581 | 50.4 | 90.5 | 2.179 | behind by 0.079 | 29.5 |
| E | 2.0324 | 48.5 | 96.5 | 2.168 | ahead by 0.136 | 35.5 |
| D-τ | 2.0458 | 45.2 | 95.0 | 2.171 | ahead by 0.125 | 33.9 |
| GRU-64 | 2.236 | — | 64.1 | | | — |
| GRU-128 | 2.018 | — | 238.8 | | | — |

None of the control arms has been measured on the Pi. The two earlier
Pi sessions put the trained LIF arm level with the measured frontier
while the ledger puts it ahead by 0.125, so these ledger positions
should be read with that gap in mind.

## Predictions, scored

| Prediction | Outcome |
|---|---|
| F worse than D-τ, at 2.10–2.22 | **Miss** — 2.0825, below the band, and not different from D-τ by the rule |
| T shows no measurable difference from D-τ (within 0.02) | Hit — −0.0042 |
| Z shows no measurable difference from R (within 0.03) | **Miss** — 0.0511 worse |
| Z better than L | Hit — 0.0844 better |
| E shows no measurable difference from D-τ | **Miss** — 0.0134 better |
| E's median τ_m between 0.4 and 1.2 | Hit — 0.79 to 0.82 |
| Fewer than 20% of E's neurons at the 0.3 clamp | Hit — 0 to 0.4% |
| Seed range below 0.03 in every arm | **Miss** — F 0.0435 |
| Spike rate 0.05–0.2 in every arm | Hit — 0.081 to 0.135 |

Four of nine missed.

## What it means

- **Speed carries most of the trained gain; the slow tail carries the
  rest and steadies it.** A layer with every neuron at τ_m = 0.6 and no
  training of the operator reaches 2.0825, against 2.4164 for the same
  layer at τ_m = 8. That is 0.334 of the 0.371 BPC that training the
  time constants bought. The registered rule cannot separate F from D-τ
  because F's seeds spread over 0.0435. Outside the rule: each of F's
  three seeds is worse than each of D-τ's three, and F fires 45% more
  spikes. The transplanted spectrum (arm T), which adds the minority of
  slow neurons, has the smallest seed range of any arm in the project
  (0.0035).
- **The learned spectrum is what matters, not learning it alongside the
  weights.** Arm T takes one seed's final time constants, holds them
  fixed from the start and trains fresh weights on three seeds. It
  matches D-τ (2.0416 against 2.0458) with fewer spikes. A spectrum
  found once can be reused as a fixed operator.
- **The resonator's gain was part rotation and part speed.** Removing
  the rotation costs 0.051 BPC; what remains is still 0.084 better than
  the log-spaced arm. So about three fifths of the fixed resonator's
  0.136 advantage came from input reaching the membrane in the same
  step, and about two fifths from rotation. My earlier reading that the
  gain was mostly speed was right in direction and too strong: rotation
  has a measurable effect of its own in the fixed operator. The Z runs
  had not converged, which could shrink the rotation share a little.
- **The 0.6 clamp was hiding a slow synapse.** With τ_s = 1, between a
  quarter and a third of D-τ's neurons piled up at the lower clamp. With
  τ_s = 0.25 and the clamp lowered to 0.3, almost none do: the median
  τ_m settles near 0.8 and the 5th percentile near 0.48. Neurons were
  pressing against the clamp to make up for the delay in the synaptic
  filter, not because they wanted a membrane faster than 0.6. Arm E is
  the best SNN result in the project at 2.0324, 0.0134 better than D-τ.
- **Nothing here changes the position against the GRU.** E's gain over
  D-τ is 0.013 BPC at 1.6% more ledger cost. The trained LIF family is
  ahead of the GRU frontier on the ledger and, where measured, level
  with it on the Pi.

## Limits of this result

- E's margin over D-τ passes the rule by 0.003 (0.0134 against a
  threshold of 0.0105). All three E seeds are better than all three D-τ
  seeds, but the difference is small and E-s1 had not converged.
- Arm E changes two things at once, τ_s and the clamp. Since almost no
  neuron reaches the new clamp, the change in τ_s is the likelier cause,
  but the two were not separated.
- Arm T uses one spectrum, D-τ seed 0's. Whether spectra from other
  seeds transplant equally well was not tested. T-s0 shares its seed
  with the run that produced the spectrum.
- Arm F's τ_m = 0.6 is the old clamp value, not a tuned choice. Arm E
  suggests the preferred fixed value depends on τ_s.
- No control arm has a Pi energy measurement.
- One corpus, 10 M characters, one size, no per-arm tuning.

## Deviations from the registration

- **Run time** was 4.3 hours against the estimated 3.5.
- **Two chains of 12 threads ran concurrently** on 18 cores, as in the
  earlier rung 4 runs. G0 reproduced its reference while sharing the
  machine.
- Trained weights are in `models/rung4/` locally and are not committed.
