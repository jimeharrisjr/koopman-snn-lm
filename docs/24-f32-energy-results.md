# 24 — Lean f32 and f64 inference paths, measured energy: results

**Run:** 2026-12-11, 09:56–11:54 EST, with one interruption (see
Deviations). Raspberry Pi 5, one thread, FNIRSI FNB58 meter. Protocol:
`docs/23-f32-energy-preregistration.md` (commit `d24e1b3`, pushed
before any lean path ran on the Pi). Driver: `baselines/pi_energy7.py`.
Per-run table: `results/f32-energy.tsv`; driver output:
`results/f32-energy-run.txt` and `results/f32-energy-run2.txt`; raw
samples: `results/f32-energy/`.

## Answer

The lean f32 paths make **both models 2 to 3 times cheaper** than the
paths measured in `docs/22`. The comparison between them barely moves:
in f32 the SNN costs **0.63, 0.69, 0.89 and 1.28 times** an
equal-quality GRU at 128, 256, 512 and 1024 neurons (it was 0.66, 0.77,
0.91 and 1.10). **The half-cost margin is met at no size.** The SNN's
cost per ledger operation still grows with size, by 1.66 times from 128
to 1024 neurons, so the growth is not gone.

## Registered result

| model (seed 0) | test BPC | f32 chars/s | f32 net W | f32 net µJ/char | range | lean f64 net µJ/char | range | `docs/22` net µJ/char |
|---|---|---|---|---|---|---|---|---|
| SNN, 128 neurons | 2.3578 | 381,494 | 2.09 | 5.47 | 5.36–5.64 | 8.44 | 8.09–8.64 | 11.61 |
| SNN, 256 neurons | 2.1722 | 191,720 | 2.36 | 12.30 | 12.22–12.39 | 23.32 | 23.03–23.64 | 33.18 |
| SNN, 512 neurons | 2.0331 | 92,838 | 2.88 | 30.99 | 30.68–31.45 | 64.72 | 62.89–66.68 | 86.55 |
| SNN, 1024 neurons | 1.9677 | 35,817 | 2.85 | 79.50 | 76.10–81.65 | 152.85 | 149.24–155.47 | 193.64 |
| GRU-32 | 2.4957 | 341,649 | 1.85 | 5.41 | 5.26–5.66 | 8.05 | 7.83–8.31 | 9.75 |
| GRU-64 | 2.2386 | 164,880 | 2.13 | 12.93 | 12.77–13.03 | 21.82 | 21.43–22.35 | 29.74 |
| GRU-128 | 2.0215 | 63,209 | 2.33 | 36.92 | 35.87–37.76 | 68.19 | 67.72–69.13 | 101.91 |
| GRU-292 | 1.8500 | 16,739 | 3.22 | 192.27 | 188.96–196.89 | 381.76 | 378.64–385.50 | 584.49 |

Test BPC is the f32 score. The lean f64 scores are 2.3578, 2.1723,
2.0332 and 1.9682 for the SNNs and the same as f32 for the GRUs.

**Measured equal-quality ratio.**

| SNN size | f32 SNN µJ | f32 GRU µJ at equal BPC | f32 ratio | lean f64 ratio | `docs/22` ratio | ledger ratio | margin (≤ 0.5) |
|---|---|---|---|---|---|---|---|
| 128 | 5.47 | 8.63 | 0.633 | 0.614 | 0.655 | 0.647 | not met |
| 256 | 12.30 | 17.82 | 0.690 | 0.755 | 0.766 | 0.493 | not met |
| 512 | 30.99 | 34.91 | 0.888 | 1.009 | 0.908 | 0.442 | not met |
| 1024 | 79.50 | 61.96 | 1.283 | 1.312 | 1.104 | 0.505 | not met |

**Cost per ledger operation** (measured net µJ per ledger µJ):

| model | f32 | lean f64 | `docs/22` |
|---|---|---|---|
| SNN, 128 | 246 | 380 | 523 |
| SNN, 256 | 262 | 497 | 707 |
| SNN, 512 | 321 | 671 | 897 |
| SNN, 1024 | 409 | 786 | 996 |
| GRU-32 | 297 | 442 | 536 |
| GRU-64 | 202 | 340 | 464 |
| GRU-128 | 155 | 286 | 427 |
| GRU-292 | 161 | 320 | 491 |

SNN growth from 128 to 1024 neurons: **1.66 in f32**, 2.07 in lean
f64, 1.90 in `docs/22`. The registered reading "the growth is gone"
needs less than 1.2. It is not gone.

**Precision and path.**

| model | f32 ÷ lean f64 | lean f64 ÷ `docs/22` (across sessions) | f32 ÷ `docs/22` |
|---|---|---|---|
| SNN, 128 | 0.65 | 0.73 | 0.47 |
| SNN, 256 | 0.53 | 0.70 | 0.37 |
| SNN, 512 | 0.48 | 0.75 | 0.36 |
| SNN, 1024 | 0.52 | 0.79 | 0.41 |
| GRU-32 | 0.67 | 0.83 | 0.56 |
| GRU-64 | 0.59 | 0.73 | 0.43 |
| GRU-128 | 0.54 | 0.67 | 0.36 |
| GRU-292 | 0.50 | 0.65 | 0.33 |

## Gates and validity

- **F1 passed** on the Mac before registration.
- **E2 passed** for all sixteen configurations: every Pi score equals
  its Mac reference to four decimals.
- 48 scheduled runs, **one invalid**: `snn-E512-f64` in round 1 (idle
  power 4.23 W before and 3.52 W after, standard deviation 0.73 W). It
  was repeated at the end of its round, as registered, and the repeat
  was valid.
- No throttling. Idle power 3.28–3.47 W in valid runs. Every range is
  under 8% of its mean.

## Predictions, scored

| Prediction | Outcome |
|---|---|
| f32 SNN: 4–9, 8–18, 18–36, 40–90 µJ | Hit, all four — 5.47, 12.30, 30.99, 79.50 |
| f32 GRU: 3–7, 6–14, 20–40, 90–200 µJ | Hit, all four — 5.41, 12.93, 36.92, 192.27 |
| f32 ratio 0.6–1.2 at 128, 256, 512 | Hit — 0.633, 0.690, 0.888 |
| f32 ratio 0.8–1.6 at 1024 | Hit — 1.283 |
| Measured margin met at no size | Hit |
| SNN growth in cost per ledger operation 1.0–1.5 in f32 | **Miss** — 1.66 |
| f32 costs 0.55–0.90 of lean f64 for every model | **Miss** — five models below 0.55 (0.48 to 0.54); f32 helped more than predicted |
| Lean f64 at most 0.4 of `docs/22` for every SNN | **Miss** — 0.70 to 0.79 |
| Lean f64 at most 0.8 of `docs/22` for every GRU | **Miss** for GRU-32 (0.83); hit for the other three |
| Every range under 15% of its mean | Hit |
| At most three invalid runs | Hit — one |

Four of eleven missed.

## What it means

- **Single precision roughly halves the energy of both models on this
  CPU.** That is the main effect, and it is about the same for the SNN
  and the GRU, so it does not change which is cheaper.
- **The Mac did not predict the Pi for the lean f64 SNN.** On the Mac,
  stepping the layer directly was four times faster than stepping it
  through `kdmd_snn::Network`. On the Pi the same change saves only 21
  to 30 percent. I reported the Mac figure to the owner as showing that
  most of the SNN's earlier cost was execution overhead. On the Pi that
  is wrong: the crate path was not the main cost there.
- **The SNN's scaling problem on this CPU survives.** Halving the
  memory per weight lowered the growth in cost per ledger operation
  from 2.07 to 1.66, which fits a memory explanation, but did not
  remove it. At 1024 neurons the recurrent matrix is still 4 MB in f32,
  larger than the Pi's caches. The cause is still not tested directly.
- **The GRU scales better under vectorization.** Its cost per ledger
  operation falls as it grows (297 to 161 in f32), because long dense
  dot products are what NEON handles best. The SNN's rises (246 to
  409). This is why the ratio at 1024 neurons got worse (1.10 to 1.28)
  while the ratios at small sizes got slightly better.
- **Where the SNN is ahead, it stays ahead.** At 128 and 256 neurons it
  costs about two thirds of an equal-quality GRU in every path measured
  so far.

## Limits

One board, one seed per model, whole-board power. Compiler
auto-vectorization only, with no intrinsics and no BLAS; a tuned BLAS
would likely favour the GRU further. The comparison with `docs/22` is
across two sessions about ten hours apart. The lean SNN path does not
step the crate; it is gated on score.

## Deviations from the registration

- **The session was interrupted once.** At 10:51, on the 23rd
  measurement (`r2-snn-E512-f64`), the Bluetooth link to the meter
  dropped. The meter tool wrote no summary and the driver stopped. The
  22 completed measurements were on disk. The driver was changed to
  reuse completed measurements and the original pass counts, and to
  wait and repeat when the meter link drops; it was restarted at 10:52
  and the interrupted measurement was run again. No further drops
  occurred. The measurement procedure itself is unchanged.
- The owner opened an SSH session on the Pi during the resumed part.
  No run in that period failed the idle-stability checks.

## Status

No frozen decision changes. Rung 5 onward remains unauthorized.
