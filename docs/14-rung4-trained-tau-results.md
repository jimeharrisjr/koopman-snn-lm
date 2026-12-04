# 14 — Rung 4 addendum: trained time constants, results

**Run:** 2026-12-03, 17:38–20:02 EST, Apple M5 Max. Protocol:
`docs/12-rung4-trained-tau-preregistration.md` (commit `3a4d12a`, pushed
before the code existed). Code: commit `3fc207e` (`src/snn.rs`,
`src/spectrum.rs`, `src/bin/rung4b.rs`). Per-run table:
`results/rung4b-arms.tsv`; generated summary:
`results/rung4b-results.md`; logs: `results/rung4b-log-a.txt`,
`results/rung4b-log-b.txt`.

## Registered result

**Training the operator's time constants beats the fixed resonator in
all three arms, over three seeds. The trained resonator is selected.**

| arm | mean valid | mean test BPC | seed range | fresh-seed (1, 2) mean | spike rate | difference from R | verdict |
|---|---|---|---|---|---|---|---|
| R — fixed resonator (rung 4) | 2.2388 | 2.2070 | 0.0047 | 2.2070 | 0.129 | — | reference |
| D-τ — LIF from τ_m = 8 | 2.0710 | 2.0458 | 0.0105 | 2.0428 | 0.088 | −0.1612 | better |
| L-τ — LIF from log-spaced | 2.1565 | 2.1275 | 0.0220 | 2.1253 | 0.094 | −0.0795 | better |
| **R-τ — trained resonator** | **2.0646** | **2.0411** | 0.0060 | 2.0424 | 0.118 | **−0.1658** | **better** |

**Selection carried to rungs 5 and 6: R-τ**, the lowest mean validation
BPC, replacing rung 4's fixed resonator.

**The selection is by a margin too small to mean anything.** R-τ leads
D-τ by 0.0064 on validation and 0.0047 on test, inside D-τ's seed range
of 0.0105. The registered rule compares each arm with R and then takes
the lowest validation mean; it has no test for two trained arms against
each other. By quality the two are tied. D-τ is the cheaper of the two
(below). The owner may reasonably prefer it.

The seed-0 results seen before registration were not flattering
outliers: the fresh seeds are slightly better than seed 0 in both reused
arms (D-τ 2.0428 against 2.0519; L-τ 2.1253 against 2.1319).

## Gates

- **G0 passed.** D-τ seed 0 through the extended code reproduced rung
  4's validation 2.07181 and test 2.05186 exactly.
- **G1, G2 passed** for all eight runs. **G4 passed** before training.

## Per-seed results

| run | g_in | valid | test | SE | spike rate | epoch 9→10 gain |
|---|---|---|---|---|---|---|
| Dtau-s0 (rung 4) | 6.604 | 2.0718 | 2.0519 | 0.0030 | 0.0892 | 0.0036 |
| Dtau-s1 | 6.525 | 2.0751 | 2.0442 | 0.0030 | 0.0888 | 0.0027 |
| Dtau-s2 | 6.648 | 2.0662 | 2.0413 | 0.0030 | 0.0869 | 0.0006 |
| Ltau-s0 (rung 4) | 4.181 | 2.1591 | 2.1319 | 0.0031 | 0.0937 | 0.0038 |
| Ltau-s1 | 4.088 | 2.1658 | 2.1363 | 0.0030 | 0.0973 | 0.0014 |
| Ltau-s2 | 4.458 | 2.1446 | 2.1143 | 0.0030 | 0.0922 | 0.0026 |
| Rtau-s0 | 3.622 | 2.0592 | 2.0386 | 0.0030 | 0.1176 | 0.0043 |
| Rtau-s1 | 3.437 | 2.0666 | 2.0401 | 0.0030 | 0.1191 | 0.0016 |
| Rtau-s2 | 3.751 | 2.0680 | 2.0447 | 0.0030 | 0.1177 | 0.0025 |

Three runs (the seed-0 run of each arm) had last-epoch gains above the
0.003 convergence threshold.

## What training did to the operator

| run | τ percentiles 5 / 25 / 50 / 75 / 95 | within 1% of lower clamp |
|---|---|---|
| Dtau-s0 | 0.600 / 0.607 / 0.641 / 0.877 / 27.4 | 23.6% |
| Dtau-s1 | 0.600 / 0.607 / 0.641 / 0.889 / 27.9 | 23.4% |
| Dtau-s2 | 0.600 / 0.607 / 0.634 / 0.854 / 25.2 | 24.0% |
| Ltau-s0 | 0.600 / 0.604 / 0.700 / 47.0 / 342 | 31.6% |
| Ltau-s1 | 0.600 / 0.603 / 0.735 / 56.0 / 344 | 33.0% |
| Ltau-s2 | 0.600 / 0.604 / 0.706 / 41.3 / 271 | 31.8% |
| Rtau-s0 | 0.779 / 1.053 / 1.348 / 1.921 / 29.2 | 0% |
| Rtau-s1 | 0.822 / 1.065 / 1.349 / 1.977 / 50.6 | 0% |
| Rtau-s2 | 0.803 / 1.088 / 1.391 / 1.900 / 68.9 | 0% |

No neuron reached the upper clamp in any run.

| run | period 2π/ω percentiles 5 / 25 / 50 / 75 / 95 | ω = 0 | ω = π | period beyond 64 or ω = 0 | median change in ω |
|---|---|---|---|---|---|
| Rtau-s0 | 2.43 / 4.34 / 7.38 / 12.3 / ∞ | 5.9% | 1.0% | 6.1% | 0.227 |
| Rtau-s1 | 2.40 / 4.23 / 6.95 / 12.5 / ∞ | 6.8% | 0.8% | 7.0% | 0.230 |
| Rtau-s2 | 2.42 / 4.24 / 7.19 / 12.2 / ∞ | 6.8% | 1.2% | 7.0% | 0.218 |

- **The learned spectrum is the same across seeds.** Percentiles agree
  to a few percent in every arm. Training finds one answer, not three.
- **The answer is fast neurons with a slow tail.** In every arm the
  median time constant ends near one character: 0.64 (D-τ), 0.70–0.74
  (L-τ), 1.35 (R-τ). A minority stays slow, with 95th percentiles of
  25–70 characters and more in L-τ.
- **The resonator has an interior optimum; the LIF arms hit the wall.**
  With a clamp of 0.1, R-τ put no neuron below 0.7 and none at the
  clamp. The LIF arms pile a quarter to a third of their neurons at 0.6.
  The LIF neuron also has a synaptic filter of 0.5 characters in front
  of the membrane, so its total memory at the clamp is comparable to
  R-τ's median. The clamp on the LIF arms is binding, but R-τ suggests
  not much lies beyond it.
- **Rotation survives training.** Only 6–7% of resonator neurons lost
  their rotation; the periods kept their 2–64 spread, with a median of
  about 7 characters. Where it started matters, though: L-τ, which
  starts from a spread of slow neurons, ends 0.08 BPC worse than D-τ and
  keeps a long slow tail it does not need.

## Operations ledger

nJ per character. The frontier is the registered log-cost interpolation
between GRU-64 (64.1 nJ, 2.236) and GRU-128 (238.8 nJ, 2.018).

| model | test BPC | spikes per step | registered | spike-driven | GRU frontier at registered cost | position |
|---|---|---|---|---|---|---|
| R (fixed) | 2.2070 | 66.0 | 104.6 | 44.0 | 2.155 | behind |
| D-τ | 2.0458 | 45.2 | 95.0 | 33.9 | 2.171 | **ahead by 0.125** |
| L-τ | 2.1275 | 48.3 | 96.5 | 35.4 | 2.168 | ahead by 0.041 |
| R-τ | 2.0411 | 60.5 | 102.1 | 41.3 | 2.159 | **ahead by 0.118** |

**All three trained arms are ahead of the GRU frontier on the registered
operation count**, the first results in the project to be. In cost
terms, the frontier reaches D-τ's 2.046 at about 203 nJ, so D-τ gets
that quality for roughly 0.47 of the GRU cost. That is close to, and
does not test, the frozen win criterion of a two-fold margin at three
GRU sizes.

This is the ledger. On the Raspberry Pi (`docs/13-rung4-energy-results.md`)
the one D-τ model measured sat **on** the frontier, not ahead, and
resonator models cost 1.46 times LIF models there. R-τ has not been
measured.

## Predictions, scored

| Prediction | Outcome |
|---|---|
| D-τ mean 2.03–2.08, better than R | Hit — 2.0458 |
| L-τ 2.11–2.16, better than R, worse than D-τ by more than 0.04 | Hit — 2.1275, 0.082 worse |
| R-τ 2.05–2.15 | **Miss** — 2.0411, better than the range |
| R-τ better than R by at least 0.05 | Hit — 0.166 |
| D-τ is selected | **Miss** — R-τ, by 0.006 on validation |
| R-τ within 0.05 of D-τ | Hit — 0.005 |
| A quarter of neurons within 1% of the lower clamp in every D-τ and L-τ run | **Miss** for D-τ (23.4–24.0%); hit for L-τ (31.6–33.0%) |
| R-τ median τ below 2, fewer than 10% at its clamp | Hit — 1.35, none |
| Fewer than a quarter of R-τ neurons lose rotation | Hit — 6–7% |
| Seed range below 0.03, spike rate 0.05–0.15 | Hit — ranges 0.006–0.022, rates 0.087–0.119 |
| Fresh-seed mean within 0.03 of seed 0 | Hit — 0.009 and 0.007 |
| D-τ ahead of the ledger frontier | Hit |
| L-τ and R-τ not ahead | **Miss** — both ahead |

Four of thirteen missed.

## What it means

- **The operator should be trained.** Rung 3 fixed it, rung 4 compared
  fixed choices, and every fixed choice loses to training it by 0.16
  BPC or more. Rungs 5 and 6 inherit a trained operator.
- **Which block to train matters little; where it starts matters
  some.** Trained LIF and trained resonator tie at 2.04–2.05. The same
  LIF block started from the log-spaced grid ends at 2.13.
- **The fixed resonator's rung-4 win was mostly speed, not rotation.**
  Trained LIF neurons, which cannot rotate, match the trained
  resonator. What all three arms learn is a short time constant. The
  control that would settle this directly, a fixed fast arm with no
  training, was not run.
- **The SNN is ahead of the GRU on the operation ledger for the first
  time, and level with it on a CPU.** The gap between those two
  statements is the implementation: the measured energy per ledger
  operation is about twice the GRU's.

## Limits

- The LIF lower clamp (0.6) binds in D-τ and L-τ.
- No per-arm tuning; three seed-0 runs were still improving at epoch 10.
- The trained arms have 512 (LIF) or 1,024 (resonator) more parameters
  than the fixed arms' 289,819.
- One corpus, one size, 10 M characters. The frontier uses two GRU
  points from rung 3.
- Only one D-τ seed has measured energy, from a descriptive
  configuration. R-τ's measured energy is owed before any cost claim
  for the selected arm.

## Deviations from the registration

- **A synthetic smoke run** of the trained resonator (two short epochs
  on rung 3's Markov source) was made before launch to check the code
  ran. The registration did not mention a pilot. It read no corpus text
  and fixed nothing.
- **Launch waited for the Pi measurement to finish**, so the Mac was not
  loaded while reading the meter; the registration did not say so.
- The G0 run's row is named `Dtau-check-s0`; the D-τ seed-0 numbers in
  the tables are rung 4's, which it reproduced.
- Trained weights are in `models/rung4/` locally and are not committed.
