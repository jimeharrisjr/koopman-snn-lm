# 26 — Rung 5 (token-dependent decay) and the 1024-neuron schedule check: results

**Run:** 2026-12-11, 15:47–19:32 EST, M5 Max, two runs side by side.
Protocol: `docs/25-rung5-preregistration.md` (commit `00cbab8`, pushed
before any rung 5 code existed; code in `634be57`). Per-run table:
`results/rung5-arms.tsv`; logs: `results/rung5-log-a.txt`,
`results/rung5-log-long.txt`; generated report:
`results/rung5-results.md`.

## Answer

**Rung 5 does not pass.** A membrane time constant per character (arm
A) is worse than the adopted operator (arm E) at 256 neurons, by 0.018
test BPC, and not different from it at 512 (better by 0.006, inside the
seed band). The idea is falsified as registered. The operator stays
arm E.

**The 1024-neuron model was under-trained.** Twenty epochs lower seed
0's test BPC from 1.9695 to 1.9451, a gain of 0.024 against a threshold
of 0.011.

# Part A — Rung 5

## Per-seed results

| run | valid | test | spike rate | last-epoch gain |
|---|---|---|---|---|
| E256-s0 | 2.2008 | 2.1723 | 0.1675 | 0.0026 |
| E256-s1 | 2.1952 | 2.1725 | 0.1671 | 0.0043 |
| E256-s2 | 2.1971 | 2.1660 | 0.1663 | 0.0038 |
| A256-s0 | 2.2178 | 2.1891 | 0.1506 | 0.0015 |
| A256-s1 | 2.2185 | 2.1895 | 0.1509 | 0.0032 |
| A256-s2 | 2.2231 | 2.1859 | 0.1465 | 0.0020 |
| E512-s0 | 2.0568 | 2.0313 | 0.0916 | 0.0020 |
| E512-s1 | 2.0593 | 2.0365 | 0.0955 | 0.0042 |
| E512-s2 | 2.0553 | 2.0295 | 0.0969 | 0.0029 |
| A512-s0 | 2.0530 | 2.0265 | 0.0818 | 0.0026 |
| A512-s1 | 2.0541 | 2.0257 | 0.0826 | 0.0033 |
| A512-s2 | 2.0499 | 2.0264 | 0.0822 | 0.0034 |

The E rows are the earlier runs (`docs/20`, `docs/18`), not retrained.

## Registered statistics

| N | arm | mean valid | mean test | seed range | spike rate | ledger nJ | mean ratio | conservative ratio | margin (≤ 0.5) |
|---|---|---|---|---|---|---|---|---|---|
| 256 | E | 2.1977 | 2.1703 | 0.0065 | 0.167 | 46.9 | 0.493 | 0.510 | not met |
| 256 | A | 2.2198 | 2.1882 | 0.0036 | 0.149 | 45.9 | 0.537 | 0.552 | not met |
| 512 | E | 2.0571 | 2.0324 | 0.0070 | 0.095 | 96.5 | 0.442 | 0.465 | met |
| 512 | A | 2.0524 | 2.0262 | 0.0008 | 0.082 | 93.6 | 0.413 | 0.425 | met |

**The rung's test.**

| N | A better than E by | larger seed range | by the rule |
|---|---|---|---|
| 256 | −0.0179 | 0.0065 | A is worse than E |
| 512 | +0.0062 | 0.0070 | no difference |

Rung 5 needed A better by the rule at both sizes. It is better at
neither.

**Selection.** As registered: the operator stays arm E. The owner
decides what follows; nothing further is authorized.

## Learned time constants (descriptive)

| run | median τ_m, all characters | median for space | longest median (character) | median neuron's largest ÷ smallest τ_m | share at lower clamp |
|---|---|---|---|---|---|
| A256-s0 | 1.71 | 1.03 | 2.65 (x) | 1,663 | 0.044 |
| A256-s1 | 1.71 | 1.12 | 2.96 (q) | 1,645 | 0.041 |
| A256-s2 | 1.67 | 1.05 | 2.71 (v) | 1,607 | 0.045 |
| A512-s0 | 2.27 | 1.40 | 4.09 (q) | 757 | 0.013 |
| A512-s1 | 2.32 | 1.40 | 3.95 (x) | 650 | 0.014 |
| A512-s2 | 2.25 | 1.35 | 3.86 (q) | 613 | 0.015 |

- **Space has the shortest median τ_m in all six runs.** Rare letters
  (q, x, z, j, k, v, y) have the longest. The per-character lists are
  in `results/rung5-results.md`.
- **The spread within a neuron is extreme.** The full clamp range is
  512 ÷ 0.3 = 1,707. At 256 neurons more than a quarter of neurons
  span all of it: at least one character drives them to the upper
  clamp and another to the lower. The training used the freedom it
  was given; that did not turn into better prediction.

## Gates

- **G0 passed:** `E256-s0` through the rung 5 binary gives validation
  2.20075804902959 and test 2.172268316804705, equal to the recorded
  values in every printed digit.
- **G2a passed** on `E256-s0` and on the Part B model: the mirror and
  the crate give the same score.
- **G2b passed** for all six arm A models, with all 27 characters
  producing spikes in each.
- G1, G2c, G3 and G5 passed in `cargo test` before training.

## Predictions, scored

| Prediction | Outcome |
|---|---|
| A better by 0.010–0.040 at 512 | **Miss** — better by 0.006, inside the seed band |
| A better by 0.010–0.050 at 256 | **Miss** — worse by 0.018 |
| Rung 5 passes | **Miss** |
| Arm A seed range below 0.03 | Hit — 0.0036 and 0.0008 |
| Arm A spike rate in 0.05–0.25 | Hit — 0.149 and 0.082 |
| Space has the shortest median τ_m at both sizes | Hit — in all six runs |
| Median neuron's largest τ_m at least twice its smallest | Hit — 613 to 1,663 times |
| Conservative margin met at 512 and at 256 | **Miss** at 256 (0.552); hit at 512 (0.425) |
| At least two arm A runs with last-epoch gain above 0.003 | Hit — three |

Four of nine missed, including the rung's main prediction.

# Part B — 1024 neurons, 20 epochs

| run (arm E, seed 0) | valid | test | spike rate | last-epoch gain | ledger nJ | ratio to GRU at equal BPC |
|---|---|---|---|---|---|---|
| 10 epochs (`docs/20`) | 1.9921 | 1.9695 | 0.0497 | 0.0032 | 195.3 | 0.516 |
| 20 epochs | 1.9662 | 1.9451 | 0.0498 | 0.0004 | 195.4 | 0.409 |

**Under-trained by the rule:** lower by 0.0244, threshold 0.011. The
spike rate, and so the ledger cost, did not change. The 20-epoch run
had nearly stopped improving (last-epoch gain 0.0004).

| Prediction | Outcome |
|---|---|
| Test BPC 1.930–1.955 | Hit — 1.9451 |
| Ratio for this seed below 0.50 | Hit — 0.409 |
| Last-epoch gain below 0.003 | Hit — 0.0004 |

# What it means

- **Token-dependent decay, in this form, is not worth carrying.** It
  hurts at 256 neurons and gives nothing measurable at 512. The
  ladder's own falsifier applies.
- **Why it fails is not established.** The learned constants are
  sensible in direction (space resets, rare letters hold), so the
  mechanism does something. Possible reasons it does not pay: most
  neurons already have τ_m near two characters, leaving the decay
  little state to act on; the 26 extra constants per neuron see far
  fewer updates each, and many run to the clamps; and arm A fires
  less (0.149 against 0.167 at 256), which may cost information. None
  of these was tested.
- **The sign differs by size.** A is worse at 256 and nominally better
  at 512. Two sizes cannot show a trend, and no larger size was
  registered.
- **The size sweep understated the 1024-neuron model.** With 20 epochs
  its ledger ratio for seed 0 is 0.409, against 0.516. The finding in
  `docs/20` that the ratio does not improve with size rests partly on
  a recipe that under-trains the largest model. This is one seed. The
  smaller sizes were not rerun at 20 epochs, and several of their
  runs were also still improving at epoch 10, so the comparison across
  sizes at a longer schedule is not known.

# Limits

Two sizes and three seeds for arm A; one seed for Part B. One form of
`A(u)`: a per-character membrane constant, with the synaptic constant
fixed and no dependence on state. Arm A is scored by the in-repository
mirror, covered by gates G0, G2a and G2b. The GRU baselines were not
retrained on a longer schedule; whether they would also gain is not
known. No measured energy.

# Deviations from the registration

None.

# Status

Rung 5 is done and did not pass. The operator stays arm E. `docs/20`
stands as the result of its registered recipe. Rung 6 onward remains
unauthorized.
