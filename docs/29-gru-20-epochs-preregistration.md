# 29 — GRU baselines at 20 epochs: pre-registration

**Registered:** 2026-12-12 · **Status:** frozen before any GRU has been
trained for more than 10 epochs and before the training script has
been changed. Authorized by the owner on 2026-12-11 ("retrain the GRUs
at 20 epochs after the sweep finishes"). This is not a ladder rung.

## Question

`docs/28` found every SNN size under-trained at 10 epochs, and reported
ratios against a GRU curve trained for 10 epochs. With the GRUs given
the same 20 epochs, what is the equal-quality ledger ratio, and is the
half-cost margin met?

## What exists before this registration

- The SNN at 20 epochs (`docs/28`): mean test BPC 2.3338, 2.1343,
  1.9974, 1.9424 at 128, 256, 512, 1024 neurons; worst seeds 2.3358,
  2.1383, 2.0006, 1.9468; ledger 22.2, 46.9, 96.2, 194.4 nJ.
- The GRUs at 10 epochs: mean test BPC 2.4898, 2.2360, 2.0176, 1.8497
  at hidden 32, 64, 128, 292. Every one chose learning rate 0.003.
  Their last-epoch gains were near 0.0006.

## Runs

`baselines/gru.py` with one change: the epoch count is read from the
environment and set to **20**. The schedule stretches as it did for the
SNN: the starting rate for epochs 1–10, a quarter of it for 11–15, a
sixteenth for 16–20. Everything else is rung 3's: one-hot input,
PyTorch GRU, 64 streams, window 64, Adam, gradient-norm clip 1.0, two
threads.

Rung 3's selection procedure is rerun at 20 epochs, so the GRU keeps
the benefit of choosing its learning rate: per size, rates 0.001 and
0.003 on seed 0, then seeds 1 and 2 at the rate with the lower seed-0
validation BPC. Hidden sizes **32, 64, 128, 292**: sixteen runs, written
to `results/gru20.tsv`.

**Gate G0.** The changed script at its default of 10 epochs, hidden 32,
rate 0.003, seed 0, reproduces the recorded validation
2.5372066318178073 and test 2.495719946770768 to 5e-4.

## Registered statistics

1. **Per GRU size:** chosen learning rate, 3-seed mean validation and
   test BPC, seed range, last-epoch gain per run.
2. **Gain from the longer schedule, per GRU size:** 10-epoch mean test
   BPC minus 20-epoch mean. Under-trained iff the gain is above 0.01
   and above the larger of the two seed ranges, the rule of `docs/27`.
3. **Equal-quality ledger ratio, per SNN size, both models at 20
   epochs:** mean and conservative, exactly as `docs/19`, from the SNN
   runs of `docs/28` and the GRU curve of this run.
4. **The margin on the ledger.** Met at a size iff the conservative
   ratio is at most 0.5. **Met at three quality levels iff that holds
   at three or more of the four SNN sizes**, the reading used in
   `docs/20`. Two limits are fixed now:
   - no SNN reaches the quality of the large GRU (about 1.85), so the
     three levels are not the small, medium and large GRU's own, as
     the frozen decision words it;
   - this is the ledger. Measured energy on the Pi showed the margin
     met at no size (`docs/22`, `docs/24`), with models trained for 10
     epochs. This run does not change those measurements.
5. **Trend,** as `docs/19`: the ratio improves with size iff the mean
   ratio at N = 1024 is lower than at N = 256 by more than 0.05.
6. **Matched parameters (descriptive),** as `docs/19`: N = 512 against
   GRU-292, N = 256 against GRU-128, N = 128 against GRU-64, BPC
   difference and ledger ratio, both at 20 epochs.

## Predictions (stated before any run)

- Every size chooses learning rate 0.003 again.
- The GRUs gain less than the SNN did: 0.008–0.025 at each size,
  against the SNN's 0.025–0.036. Under-trained by the rule at 128 and
  292. I do not predict 32 and 64.
- Mean ratio: 0.57–0.66 at 128 neurons, 0.41–0.47 at 256, 0.35–0.42 at
  512, 0.42–0.50 at 1024.
- The conservative ratio is at most 0.5 at 256 and 512 and above it at
  128. I do not predict 1024, which I expect within 0.03 of 0.5. So I
  do not predict whether the margin is met at three levels.
- The ratio does not improve with size by the rule.
- At matched parameters the SNN is worse on BPC in all three pairs, by
  0.10–0.20.
- Every GRU last-epoch gain is below 0.002.

## What is not done

No SNN retraining. No Pi measurement. No change to the frozen
decisions follows automatically; if the margin is met on the ledger,
that is reported and the owner decides what it means beside the
measured result.

## Cost

About 35 minutes for the longest run; the four sizes run side by side,
two runs at a time each. About 1.5 hours.
