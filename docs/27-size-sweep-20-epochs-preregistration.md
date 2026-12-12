# 27 — Size sweep at 20 epochs: pre-registration

**Registered:** 2026-12-11 · **Status:** frozen before the sweep binary
for this run exists and before any model below has been built, with one
exception stated under "What exists". Authorized by the owner on
2026-12-11 ("rerun the size sweep at 20 epochs"). This is not a ladder
rung.

## Question

`docs/26` found that arm E at 1024 neurons, seed 0, gains 0.024 test
BPC from 20 epochs in place of 10. `docs/20` concluded that the
equal-quality cost ratio does not improve with size. Does that
conclusion survive when every size is trained for 20 epochs?

## What exists before this registration

- The 10-epoch sweep (`docs/20`): 3-seed mean test BPC 2.3624, 2.1703,
  2.0324 and 1.9678 at 128, 256, 512 and 1024 neurons.
- **One run of this sweep already exists:** `E1024x20-s0` from
  `docs/26`, test BPC 1.9451, spike rate 0.0498. It was trained by the
  recipe below and is used as seed 0 at 1024 neurons, not retrained.
  The predictions were written knowing it.
- GRU baselines at hidden 32, 64, 128 and 292, three seeds each, all
  trained for 10 epochs.

## Models

Arm E exactly as in `docs/19`, at **N = 128, 256, 512, 1024**, seeds
0, 1, 2, with one change: **20 epochs**. The registered schedule
stretches with the epoch count: learning rate 0.01 for epochs 1–10,
0.0025 for 11–15, 0.000625 for 16–20. Nothing else changes and nothing
is tuned per size. Eleven new runs.

## Gates

- **G0.** `E128-s0` retrained for 10 epochs through the new binary
  reproduces the recorded validation 2.4071731666446103 and test
  2.3578182007574227 to 5e-5 (`results/sweep-arms.tsv`).
- **G1.** Every untrained model scores log2(27) BPC.
- **G2, G2a.** Every trained model's mirror emits the same spikes as
  the crate and scores the same.
- **G5.** `cargo test` passes before training.

## The GRU baselines are not retrained

The owner asked for the SNN sweep. The GRU curve used below is the
existing one, trained for 10 epochs. The GRU runs had nearly stopped
improving at epoch 10 (last-epoch gains near 0.0006), but so, under
the same decaying schedule, had some SNN runs that then gained from a
longer one. Whether the GRUs would gain from 20 epochs is not known.

Consequence, fixed now: **no claim that the frozen win margin is met
will be made from this run.** The frozen decision asks for the same
training text and matched models; an SNN given twice the GRU's epochs
is not that. The ratios below are reported "against the 10-epoch GRU
curve". Retraining the GRUs for 20 epochs would need its own
authorization.

## Registered statistics

Ledger as in `docs/19`.

1. **Per size:** 3-seed mean validation and test BPC, seed range,
   spike rate, ledger nJ per character, last-epoch gain per run.
2. **Gain from the longer schedule, per size:** 10-epoch mean test BPC
   minus 20-epoch mean. A size was **under-trained** iff the gain is
   above 0.01 and above the larger of the two seed ranges.
3. **Equal-quality cost ratio against the 10-epoch GRU curve, per
   size:** mean and conservative, as `docs/19`. The conservative ratio
   being at most 0.5 is reported per size, and the count of sizes
   where it holds.
4. **Trend,** as `docs/19`: "the ratio improves with size" iff the
   mean ratio at N = 1024 is lower than at N = 256 by more than 0.05.
5. **Learned time constants per size (descriptive):** τ_m percentiles
   and the share at the lower clamp.

## Predictions (stated before any new run)

- Mean test BPC: 2.350–2.360 at 128, 2.155–2.167 at 256, 2.012–2.024
  at 512, 1.935–1.955 at 1024.
- Under-trained by the rule at 512 and 1024; not at 128. I do not
  predict 256.
- Spike rate within 0.01 of the 10-epoch value at every size. Seed
  range below 0.02 at every size.
- Mean ratio against the 10-epoch GRU curve: 0.59–0.65 at 128,
  0.43–0.49 at 256, 0.37–0.43 at 512, 0.38–0.44 at 1024.
- The conservative ratio is at most 0.5 at 256, 512 and 1024, and not
  at 128.
- **The ratio still does not improve with size by the rule:** the
  mean ratio at 1024 is lower than at 256 by less than 0.05. The
  longer schedule helps every size above 128, not only the largest.
- Every run's last-epoch gain is below 0.003.

## What is not done

No GRU retraining. No per-size tuning. No Pi measurement. No size above
1024. `docs/20` stands as the result of its registered recipe. No
change to the frozen decisions follows automatically.

## Cost

About 2 to 4 hours per N = 1024 run, 50 minutes per N = 512 run, less
for the smaller sizes: about 7 hours in two chains of 12 threads on
the M5 Max.
