# 31 — Rung 6 (reduced-order inference) and the 40-epoch check: pre-registration

**Registered:** 2026-12-13 · **Status:** frozen before any rung 6 code
exists, before any recurrent matrix has been factorized or its spectrum
looked at, and before any model has been trained beyond 20 epochs.
Authorized by the owner on 2026-12-13 ("run rung 6 and the 40-epoch
check").

Rung 5 did not pass. The ladder says a failure stops the climb. The
owner authorized rung 6 after that result, on arm E, the operator rung
5 left in place.

# Part A — Rung 6: reduced-order inference

## Question

The ladder's rung 6: "Reduced-order inference. DMDc compression of
trained recurrent layers; quality against operations per token as rank
and spike rate fall." Can the trained recurrent layer be replaced by a
low-rank one, or the spike rate lowered, so that the SNN costs less at
equal quality?

## Models

The six arm E models trained for 20 epochs in `docs/28`: N = 512 and
N = 1024, seeds 0, 1, 2. Nothing is retrained from scratch.

## The arithmetic, stated first

A rank-r recurrent matrix is `U Vᵀ`. Each presynaptic spike adds one
r-vector; the result is then multiplied by `U`, which is dense. On the
ledger the recurrent step changes

- from s̄·N additions (s̄ spikes per step, about 48 at both sizes)
- to s̄·r additions and N·r multiply-accumulates.

A multiply-accumulate costs five additions, so **the factorized layer
is cheaper only when r is below about s̄ ÷ 5, about 10.** The
recurrent additions are also only 23% of the registered ledger (the
dense readout charge is 64%). At r = 8 the whole saving is under 4% of
the ledger, which is worth about 0.005 BPC on the GRU curve. This was
worked out before any run and is the reason for the prediction below.

## Arms

For each model and each configuration, the recurrent matrix or the
drive scale is changed and nothing else.

**DMDc compression, rank r.** The layer is the Koopman
linear-plus-control step `x' = A x + B_s s + B_u u`, with the spikes s
and the character u as controls. `A` and `B_u` are known in closed
form and stay exact. The only block to identify is the spike-control
matrix, which is the recurrent weight matrix. Its best rank-r fit to
data is a reduced-rank regression: with d_t = W_rec s_t the recurrent
drive recorded while the trained model reads the first 1,000,000
training characters, and Q_r the leading r eigenvectors of Σ d_t d_tᵀ
(no centering),

    W_r = Q_r Q_rᵀ W_rec.

This is the projection of the recurrent layer onto the leading r modes
of its own drive. **This is where DMDc does work in this rung.** The
crate's `identify` module is not used: it fits a dense state operator,
which here is known. The eigendecomposition is done with `faer`.

**SVD truncation, rank r (the control without data).** The leading r
singular triplets of `W_rec`. Comparing the two shows what the data
supplied.

**Threshold scale c (the spike-rate axis).** Threshold raised to c
times its trained value. For this linear layer that is exactly the
same as dividing the input and recurrent weights by c, which is how it
is implemented.

**Configurations.**

| set | configurations | fine-tuned |
|---|---|---|
| reference | the trained model | no |
| DMDc | r = 4, 8, 16, 32, 64, 128, 256 | no |
| SVD | r = 4, 8, 16, 32, 64, 128, 256 | no |
| threshold | c = 1.25, 1.5, 2.0 | no |
| control | the trained model | one epoch |
| DMDc | r = 8, 16, 32, 64 | one epoch, `W_r` held fixed |
| threshold | c = 1.25, 1.5, 2.0 | one epoch |

**Fine-tuning** is one epoch over the training split at learning rate
0.000625 (the last rate of the 20-epoch schedule), a fresh optimizer,
everything else as training. For the DMDc arms the recurrent matrix is
held fixed so its rank stays r; the input weights, readout and time
constants train. For the threshold arms everything trains, so the
spike rate may drift back; the measured rate is what the ledger uses.
**The control** gives the uncompressed model the same extra epoch, so
that no gain from more training is credited to compression.

Every model is scored through the crate as before: a compressed
recurrent matrix is still an N × N matrix the crate can step.

## Ledger

| layer | multiply-accumulates | additions |
|---|---|---|
| dense recurrence (reference, threshold arms) | 32N | (1 + s̄)·N |
| rank r (DMDc, SVD) | 32N + N·r | N + s̄·r |

s̄ is the measured mean spike count on the test split. Energy and the
equal-quality ratio are as `docs/19`, against the **20-epoch GRU
curve** of `docs/30`. A configuration whose test BPC is worse than
GRU-32's has no ratio.

Reported beside it, descriptive: the same with the readout charged as
the code computes it (27 additions per spike in place of 27N
multiply-accumulates), which rung 3 also reported.

## Gates

- **G0.** Each loaded model, scored through the rung 6 binary,
  reproduces its recorded validation and test BPC to 5e-5.
- **G2.** For every configuration the mirror emits the same spikes as
  the crate.
- **G3 (test).** At r = N both compressions return `W_rec` to 1e-8
  relative error. The rank of `W_r` is at most r. On the data it was
  fitted to, the DMDc matrix has drive error no larger than the SVD
  matrix of the same rank.
- **G4 (test).** With the recurrent matrix held fixed, an epoch leaves
  it unchanged bit for bit. With the flag off, training is unchanged
  (covered by G0 of Part B below).
- **G5.** `cargo test` passes before any run.

## Registered statistics

1. **Per size and configuration:** 3-seed mean validation and test
   BPC, spike rate, ledger nJ, mean equal-quality ratio; and the BPC
   loss against the reference (not fine-tuned) or the control
   (fine-tuned).
2. **The rung's test.** A configuration **wins** at a size iff its
   mean ratio is lower than its comparator's by more than 0.02 and its
   ratio is lower than the comparator's in each of the three seeds.
   The comparator is the reference for configurations not fine-tuned
   and the control for fine-tuned ones. **Rung 6 passes iff some DMDc
   configuration wins at either size.** The threshold arms are judged
   by the same rule and reported separately as the spike-rate axis.
3. **What the data supplied.** At each size and rank, not fine-tuned:
   DMDc test BPC minus SVD test BPC. DMDc is better at a rank by the
   project's rule (more than 0.01 and more than the larger seed
   range).
4. **Descriptive:** the share of drive energy in the leading r modes;
   the singular values of `W_rec`; the spike-driven-readout ledger.

## Predictions (stated before any code)

- **Rung 6 does not pass.** No DMDc configuration wins at either size.
  The ranks that could save operations (4 and 8) lose far more than
  0.005 BPC; the ranks that keep quality cost more than the dense
  layer. I hold this at about four in five.
- Not fine-tuned: the BPC loss at r = 64 is above 0.10 at both sizes,
  and at r = 256 above 0.01 at N = 512.
- DMDc is better than SVD by the rule at every rank up to 64, at both
  sizes.
- Fine-tuned: the loss against the control is above 0.15 at r = 8 and
  between 0.02 and 0.15 at r = 64, at both sizes.
- The control gains less than 0.005 from its extra epoch.
- Threshold: c = 1.25 lowers the spike rate by 10–30% and loses more
  than 0.02 BPC without fine-tuning. Fine-tuned, it loses 0.003–0.03
  against the control. No threshold configuration wins.
- The same verdict holds on the spike-driven-readout ledger.

## What is not done

No training of a low-rank factorization from scratch, and no
fine-tuning of the factors themselves. No sparsification or pruning.
No compression of the readout or input weights. No rate penalty in
training. No Pi measurement. Sizes 512 and 1024 only.

# Part B — Are the models still under-trained at 20 epochs?

## Runs

- Arm E, N = 512, seed 0, **40 epochs**: learning rate 0.01 for epochs
  1–20, 0.0025 for 21–30, 0.000625 for 31–40.
- GRU, hidden 128, seed 0, rate 0.003, **40 epochs**, the same
  stretch.

These two were chosen because they sit at the same quality (1.997 and
1.995 test BPC at 20 epochs). Everything else as `docs/27` and
`docs/29`.

**Gate G0.** Arm E, N = 128, seed 0, 10 epochs through the rung 6
binary reproduces validation 2.4071731666446103 and test
2.3578182007574227 to 5e-5.

## Registered statistics

1. Validation and test BPC, spike rate (SNN), last-epoch gain.
2. **Still under-trained at 20 epochs iff** the 40-epoch test BPC is
   lower than the same seed's 20-epoch value (SNN 2.0006, GRU 1.9973)
   by more than 0.01.
3. Descriptive: the SNN's gain minus the GRU's.

## Predictions

- SNN gain 0.010–0.020: still under-trained.
- GRU gain 0.004–0.012; I do not predict which side of 0.01.
- The SNN gains more than the GRU, by less than 0.01.

# Cost

Part B: about 2 hours for the SNN and 1 hour for the GRU, started
first. Part A: six processes side by side, about 10 hours.
