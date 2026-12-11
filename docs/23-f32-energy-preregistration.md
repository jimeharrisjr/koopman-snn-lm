# 23 — Lean f32 and f64 inference paths, measured energy: pre-registration

**Registered:** 2026-12-11 · **Status:** frozen before any of the lean
paths has run on the Raspberry Pi. Authorized by the owner on
2026-12-11 ("let's do the f32 inference path and re-measure on the
Pi"). This is not a ladder rung and trains nothing.

## Question

`docs/22` found that on the Pi the SNN costs 0.66 to 1.10 times an
equal-quality GRU, and that its measured energy per ledger operation
doubles from 128 to 1024 neurons while the GRU's stays flat. Both
models ran scalar f64 code, the SNN through `kdmd_snn::Network`.

With both models given a lean, vectorizable inference path in single
precision, what is the measured equal-quality ratio, and does the SNN's
cost per ledger operation still grow with size?

## What is new

`src/fast.rs`, used by new kinds of `infer_bench`:

- **SNN (arm E):** the same per-neuron operator, input, recurrence,
  reset and readout as the trained model, stepped directly, not through
  `kdmd_snn::Network`. One contiguous weight column is added per
  presynaptic spike. The state update is one branch-free loop; the
  threshold scan is a second loop.
- **GRU:** PyTorch's equations as before. Dot products keep 16 running
  sums so the reduction can use NEON. Sigmoid and tanh stay scalar.
- Both use fused multiply-add. Both exist in f32 and in f64, from the
  same source by macro.

No model is retrained. Weights are the f64 files measured in `docs/22`,
converted on load.

**Departure to note.** The SNN's reported numbers have so far come from
stepping the crate. This path does not. It is gated on score below. The
layer is still the Koopman linear-plus-control step; only the code that
applies it differs.

## What exists before this registration

- `docs/22`: per-model energy of the earlier f64 paths.
- Mac runs of all sixteen configurations below, to fix reference scores
  and check the gate. Mac speeds, characters per second:

| model | earlier f64 path | lean f64 | lean f32 |
|---|---|---|---|
| SNN 128 | 260,930 | 1,042,427 | 1,345,665 |
| SNN 256 | 108,293 | 427,103 | 656,618 |
| SNN 512 | 52,128 | 212,666 | 320,512 |
| SNN 1024 | 24,925 | 105,982 | 161,872 |
| GRU-32 | 1,108,190 | 1,293,975 | 1,612,709 |
| GRU-64 | 321,754 | 490,222 | 728,343 |
| GRU-128 | 76,829 | 161,486 | 254,764 |
| GRU-292 | 12,647 | 37,881 | 65,023 |

  The lean f64 SNN is about four times faster than the crate path on
  the Mac, so most of the SNN's earlier cost was in how the step was
  executed, not in precision. The predictions were written knowing
  these speeds.
- The number of running sums in the GRU dot product (16) was chosen on
  the Mac between 8 and 16, for the GRU's benefit, before this
  registration. It is fixed now.

## Gates

- **F1 (passed on the Mac, tolerances fixed before the first run).**
  Each lean SNN scores within 0.005 test BPC of its `docs/21`
  reference; each lean GRU within 0.001. Observed: SNN differences at
  most 0.0005, spike counts equal to two decimals; GRU scores equal to
  four decimals.
- **E2.** On the Pi each configuration's test BPC is within 0.0002 of
  its Mac reference below.

## Configurations

Seed 0 of each model, one thread. Reference test BPC from the Mac:

| model | lean f32 | lean f64 |
|---|---|---|
| SNN 128 | 2.3578 | 2.3578 |
| SNN 256 | 2.1722 | 2.1723 |
| SNN 512 | 2.0331 | 2.0332 |
| SNN 1024 | 1.9677 | 1.9682 |
| GRU-32 | 2.4957 | 2.4957 |
| GRU-64 | 2.2386 | 2.2386 |
| GRU-128 | 2.0215 | 2.0215 |
| GRU-292 | 1.8500 | 1.8500 |

Sixteen configurations, named `snn-E<N>-f32`, `gru<H>-f32`, and the
same with `-f64`. Instrument, host, procedure and validity rules are
those of `docs/11-rung4-energy-preregistration.md`: passes calibrated
to at least 60 s of stepping, 30 s idle, the run, 30 s cooldown, three
rounds in table order with round 2 reversed, an invalid run repeated
once at the end of its round. Driver: `baselines/pi_energy7.py`. The
build uses default flags.

## Registered statistics

1. **Per configuration:** characters per second, net power, net µJ per
   character (mean and range over valid runs), gross µJ, test BPC.
2. **Measured equal-quality ratio, per SNN size, in f32.** As `docs/21`:
   the SNN's net energy divided by the f32 GRU curve's energy at the
   SNN's score, the curve being log energy linear in BPC between
   adjacent GRU sizes. The same in f64 is reported beside it.
3. **Measured margin at a size:** met iff the f32 ratio is at most 0.5.
   One seed per model, so without seed bands.
4. **Cost per ledger operation:** measured net µJ divided by ledger nJ
   for each configuration. The SNN's growth with size is the factor at
   1024 neurons divided by the factor at 128. It was 1.90 in `docs/22`.
   "The growth is gone" iff this is below 1.2 in f32.
5. **Precision:** f32 net energy divided by lean f64 net energy, per
   model.
6. **Against the earlier paths (descriptive, across sessions):** lean
   f64 net energy divided by the `docs/22` figure, per model.

## Predictions (stated before any Pi run of these paths)

- Net µJ per character in f32: SNN 4–9, 8–18, 18–36 and 40–90 at 128,
  256, 512 and 1024 neurons; GRU 3–7, 6–14, 20–40 and 90–200 at hidden
  32, 64, 128 and 292.
- f32 ratio 0.6–1.2 at 128, 256 and 512 neurons, 0.8–1.6 at 1024.
  **The measured margin is met at no size.** Both models get much
  cheaper; the comparison between them changes little.
- The SNN's growth in cost per ledger operation is between 1.0 and 1.5
  in f32: smaller than 1.90, and I do not predict which side of 1.2.
- Precision: f32 costs 0.55–0.90 of lean f64 for every model.
- Lean f64 costs at most 0.4 of the `docs/22` figure for every SNN and
  at most 0.8 for every GRU.
- Every range under 15% of its mean. At most three invalid runs.

## Limits

As `docs/21`. Compiler auto-vectorization, no hand-written intrinsics
and no BLAS, for either model; a tuned BLAS could move the GRU further
than the SNN. The Mac speeds above are single runs.

## Cost

48 measurements, about 1 hour 50 minutes.
