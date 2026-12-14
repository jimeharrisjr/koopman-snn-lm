# 32 — Rung 6 (reduced-order inference) and the 40-epoch check: results

**Run:** 2026-12-13, 18:18–23:17 EST, M5 Max. Protocol:
`docs/31-rung6-preregistration.md` (commit `51ea320`, pushed before any
rung 6 code; code in `3d64108`). Per-configuration table:
`results/rung6-arms.tsv`; spectra: `results/rung6-spectra.tsv`;
40-epoch rows: `results/rung6-long.tsv`, `results/gru40.tsv`; logs:
`results/rung6-log-*.txt`, `results/gru40-log.txt`; generated report
with every configuration: `results/rung6-results.md`.

## Answer

**Rung 6 does not pass.** No DMDc configuration lowers the
equal-quality cost ratio at either size. The trained recurrent layer
cannot be replaced by a low-rank one: even keeping half the rank costs
0.04 to 0.09 BPC and seven times the operations.

**The spike-rate axis gives nothing either.** Raising the threshold
barely lowers the spike rate, and one epoch of fine-tuning returns the
rate to where it was.

**Both models are still under-trained at 20 epochs.** At 40 epochs the
SNN (512 neurons, seed 0) gains 0.026 test BPC and the GRU (hidden 128,
seed 0) gains 0.016.

## Part A — compression

Three-seed means. "Loss" is test BPC above the comparator: the trained
model for configurations not fine-tuned, the fine-tuned control for
fine-tuned ones. A dash in the ratio column means the configuration is
worse than the smallest GRU, so it has no ratio.

### Not fine-tuned

| configuration | N = 512 test | loss | ledger nJ | ratio | N = 1024 test | loss | ledger nJ | ratio |
|---|---|---|---|---|---|---|---|---|
| trained model | 1.9974 | — | 96.2 | 0.409 | 1.9424 | — | 194.4 | 0.477 |
| DMDc r = 4 | 3.3843 | 1.387 | 83.5 | — | 3.3809 | 1.439 | 166.9 | — |
| DMDc r = 8 | 3.2117 | 1.214 | 92.9 | — | 3.2481 | 1.306 | 185.5 | — |
| DMDc r = 16 | 3.0216 | 1.024 | 111.7 | — | 3.0595 | 1.117 | 222.7 | — |
| DMDc r = 32 | 2.7674 | 0.770 | 149.2 | — | 2.8215 | 0.879 | 297.1 | — |
| DMDc r = 64 | 2.4643 | 0.467 | 224.3 | 12.2 | 2.5135 | 0.571 | 445.9 | — |
| DMDc r = 128 | 2.2108 | 0.213 | 374.5 | 5.84 | 2.2310 | 0.289 | 743.7 | 12.8 |
| DMDc r = 256 | 2.0377 | 0.040 | 675.0 | 3.66 | 2.0310 | 0.089 | 1339.3 | 6.98 |

### Fine-tuned one epoch

| configuration | N = 512 test | loss | ratio | N = 1024 test | loss | ratio |
|---|---|---|---|---|---|---|
| control | 1.9972 | — | 0.408 | 1.9402 | — | 0.468 |
| DMDc r = 8 | 2.6211 | 0.624 | — | 2.6071 | 0.667 | — |
| DMDc r = 16 | 2.5628 | 0.566 | — | 2.5399 | 0.600 | — |
| DMDc r = 32 | 2.4648 | 0.468 | 8.14 | 2.4465 | 0.506 | 14.8 |
| DMDc r = 64 | 2.3390 | 0.342 | 6.58 | 2.3212 | 0.381 | 12.0 |

**The rung's test.** DMDc configurations that win: none. No DMDc
configuration has a ratio below its comparator's in any seed.

### What the data supplied: DMDc against plain SVD

| rank | N = 512 DMDc | SVD | DMDc better by | N = 1024 DMDc | SVD | DMDc better by |
|---|---|---|---|---|---|---|
| 4 | 3.384 | 3.636 | 0.252 | 3.381 | 3.644 | 0.263 |
| 8 | 3.212 | 3.619 | 0.408 | 3.248 | 3.691 | 0.443 |
| 16 | 3.022 | 3.558 | 0.536 | 3.060 | 3.730 | 0.671 |
| 32 | 2.767 | 3.432 | 0.665 | 2.822 | 3.630 | 0.809 |
| 64 | 2.464 | 3.126 | 0.662 | 2.514 | 3.351 | 0.838 |
| 128 | 2.211 | 2.588 | 0.377 | 2.231 | 2.926 | 0.695 |
| 256 | 2.038 | 2.130 | 0.093 | 2.031 | 2.276 | 0.245 |

DMDc is better than SVD by the project's rule at every rank and both
sizes. Using the recorded drive is worth about a factor of two in
rank: DMDc at rank r is close to SVD at rank 2r. That is a real effect
of the data and not enough to matter.

### Spectra (descriptive)

| rank | share of drive energy, N = 512 | N = 1024 | share of squared singular values, N = 512 | N = 1024 |
|---|---|---|---|---|
| 4 | 0.719 | 0.717 | 0.084 | 0.085 |
| 16 | 0.824 | 0.820 | 0.232 | 0.179 |
| 64 | 0.926 | 0.913 | 0.550 | 0.391 |
| 256 | 0.993 | 0.976 | 0.946 | 0.777 |

Four modes carry 72% of the recurrent drive's energy, and a model
keeping only those four scores 3.38 BPC. The last 0.7% of drive energy
at N = 512 (beyond rank 256) is worth 0.04 BPC. **Drive energy is not
where the computation is.** The few large modes are most likely the
common drive shared by all neurons; what the model has learned is
spread across hundreds of small ones. The singular values of the
matrix itself decay slowly, with no gap.

### The spike-rate axis

| configuration | N = 512 rate | test | loss | ratio | N = 1024 rate | test | loss | ratio |
|---|---|---|---|---|---|---|---|---|
| trained model | 0.0933 | 1.9974 | — | 0.409 | 0.0488 | 1.9424 | — | 0.477 |
| threshold × 1.25 | 0.0903 | 2.0011 | 0.004 | 0.415 | 0.0466 | 1.9445 | 0.002 | 0.483 |
| threshold × 1.5 | 0.0879 | 2.0097 | 0.012 | 0.434 | 0.0450 | 1.9473 | 0.005 | 0.493 |
| threshold × 2 | 0.0833 | 2.0385 | 0.041 | 0.512 | 0.0423 | 1.9589 | 0.017 | 0.547 |
| control, fine-tuned | 0.0934 | 1.9972 | — | 0.408 | 0.0490 | 1.9402 | — | 0.468 |
| × 1.25, fine-tuned | 0.0936 | 1.9978 | 0.001 | 0.410 | 0.0488 | 1.9409 | 0.001 | 0.471 |
| × 1.5, fine-tuned | 0.0935 | 1.9987 | 0.002 | 0.412 | 0.0488 | 1.9422 | 0.002 | 0.477 |
| × 2, fine-tuned | 0.0936 | 2.0017 | 0.005 | 0.420 | 0.0486 | 1.9415 | 0.001 | 0.473 |

Threshold configurations that win: none.

- **Doubling the threshold lowers the spike rate by only 11 to 13%.**
  The network regulates its own rate: fewer spikes mean less recurrent
  inhibition, which brings spikes back.
- **Fine-tuning puts the rate back exactly** (0.0936 against 0.0934)
  and recovers nearly all the quality. The trained rate is where the
  loss wants it. Lowering it would need a rate penalty in training,
  which this rung did not do.

### Spike-driven-readout ledger (descriptive)

With the readout charged as the code computes it, the trained models
cost 35.2 and 71.2 nJ and their ratios are 0.149 and 0.175. No
configuration is lower than its comparator by more than 0.003 on this
ledger. The verdict is the same.

## Part B — 40 epochs

| model | epochs | validation | test | last-epoch gain |
|---|---|---|---|---|
| SNN, 512 neurons, seed 0 | 20 | 2.0198 | 2.0006 | 0.0014 |
| SNN, 512 neurons, seed 0 | 40 | 1.9927 | 1.9745 | −0.0007 |
| GRU-128, seed 0 | 20 | 2.0173 | 1.9973 | 0.0002 |
| GRU-128, seed 0 | 40 | 2.0053 | 1.9816 | 0.0000 |

- **SNN:** lower by 0.0261. Still under-trained at 20 epochs by the
  rule (threshold 0.01). Spike rate 0.0907, unchanged.
- **GRU:** lower by 0.0157. Still under-trained at 20 epochs by the
  rule.
- **The SNN gains 0.0105 more than the GRU.** On this one seed the
  512-neuron SNN goes from 0.003 behind GRU-128 to 0.007 ahead of it,
  at 96 nJ against 239 nJ on the ledger. One seed each; this is not a
  ratio and no margin claim is made from it.

## Gates

- **G0 passed** for all six models (each reproduces its recorded
  validation and test BPC), and for Part B (arm E, 128 neurons, 10
  epochs: 2.40717 and 2.35782).
- **G2 passed** for all 156 configurations.
- **G3, G4, G5 passed** before the run (16 tests).

## Predictions, scored

| Prediction | Outcome |
|---|---|
| Rung 6 does not pass | Hit |
| Loss at r = 64 above 0.10 at both sizes, not fine-tuned | Hit — 0.467, 0.571 |
| Loss at r = 256 above 0.01 at N = 512 | Hit — 0.040 |
| DMDc better than SVD by the rule at every rank to 64 | Hit — at every rank to 256 |
| Fine-tuned loss above 0.15 at r = 8 | Hit — 0.624, 0.667 |
| Fine-tuned loss 0.02–0.15 at r = 64 | **Miss** — 0.342, 0.381 |
| Control gains less than 0.005 | Hit — 0.0002, 0.0022 |
| Threshold × 1.25 lowers the rate 10–30% | **Miss** — 3% and 5% |
| Threshold × 1.25 loses more than 0.02 without fine-tuning | **Miss** — 0.004, 0.002 |
| Threshold × 1.25 fine-tuned loses 0.003–0.03 | **Miss** — 0.001 at both sizes |
| No threshold configuration wins | Hit |
| Same verdict on the spike-driven-readout ledger | Hit |
| SNN 40-epoch gain 0.010–0.020 | **Miss** — 0.0261 |
| GRU 40-epoch gain 0.004–0.012 | **Miss** — 0.0157 |
| SNN gains more than the GRU, by less than 0.01 | **Miss** — by 0.0105 |

Seven of fifteen missed. The verdict predictions all held. The misses
are of three kinds:

- **Compression was worse than I expected.** I thought an epoch of
  fine-tuning around a rank-64 matrix would recover most of the loss.
  It recovers about a quarter.
- **The spike rate is stiffer than I expected.** I treated the
  threshold as a direct control of the rate. The network compensates.
- **I under-estimated longer training for the third time**
  (`docs/27`, `docs/29`, here), for both models.

## What it means

- **The recurrent layer is the model.** Its learned content is spread
  over hundreds of low-energy directions. There is no cheap low-rank
  core to run in its place, with or without data to choose it.
- **The ledger arithmetic already said the saving was small.** A
  spiking layer pays one addition per spike per neuron, which is
  already cheap. A low-rank layer pays multiplications. Rank 8 would
  have saved 3.4% of the ledger had it kept quality; it lost 1.2 BPC.
- **Neither lever of rung 6 moves the cost ratio.** The ratio is set
  by quality per neuron, as `docs/30` concluded.
- **All reported quality figures are still training-limited.** Both
  models improve at 40 epochs, the SNN by more. The comparisons in
  `docs/30` stand as matched-budget comparisons at 20 epochs, not as
  converged ones.

## Limits

Post-hoc compression only: no low-rank factorization was trained from
scratch or had its factors fine-tuned, and a model trained to be low
rank might do better. One epoch of fine-tuning at one rate. No rate
penalty. Two sizes, three seeds. Part B is one seed per model and one
size. Ledger only; nothing was measured on the Pi.

## Deviations from the registration

None. The run took 5 hours against an estimated 10.

## Status

Rung 6 did not pass. No frozen decision changes; the operator stays
arm E. Rung 7 onward remains unauthorized.
