# 28 — Size sweep at 20 epochs: results

**Run:** 2026-12-11 22:03 – 2026-12-12 about 04:28 EST, M5 Max, two
chains. Protocol: `docs/27-size-sweep-20-epochs-preregistration.md`
(commit `11826bd`, pushed before the sweep binary was written; code in
`304d0f1`). Per-run table: `results/sweep20-arms.tsv` (and
`E1024x20-s0` in `results/rung5-arms.tsv`); logs:
`results/sweep20-log-a.txt`, `results/sweep20-log-b.txt`; generated
report: `results/sweep20-results.md`.

## Answer

**Every size was under-trained at 10 epochs**, not only the largest.
Twenty epochs lower test BPC by 0.025 to 0.036 at every size, with no
change in spike rate and so no change in ledger cost.

Against the existing 10-epoch GRU curve, the SNN's equal-quality ledger
ratio becomes **0.56, 0.40, 0.33 and 0.40** at 128, 256, 512 and 1024
neurons (it was 0.65, 0.49, 0.44 and 0.51). The conservative ratio is
at most 0.5 at three of four sizes.

**The ratio still does not improve with size**: 0.397 at 256 neurons
and 0.396 at 1024. The `docs/20` conclusion on the trend survives.

**No claim on the frozen win margin follows**, as registered: the SNN
here had twice the GRU's epochs.

## Per-seed results, 20 epochs

| run | valid | test | spike rate | last-epoch gain |
|---|---|---|---|---|
| E128x20-s0 | 2.3753 | 2.3311 | 0.2469 | −0.0009 |
| E128x20-s1 | 2.3718 | 2.3346 | 0.2583 | −0.0006 |
| E128x20-s2 | 2.3817 | 2.3358 | 0.2344 | 0.0015 |
| E256x20-s0 | 2.1657 | 2.1352 | 0.1675 | 0.0003 |
| E256x20-s1 | 2.1612 | 2.1383 | 0.1664 | −0.0015 |
| E256x20-s2 | 2.1616 | 2.1295 | 0.1658 | 0.0006 |
| E512x20-s0 | 2.0198 | 2.0006 | 0.0907 | 0.0014 |
| E512x20-s1 | 2.0201 | 1.9981 | 0.0940 | 0.0009 |
| E512x20-s2 | 2.0177 | 1.9936 | 0.0952 | 0.0016 |
| E1024x20-s0 | 1.9662 | 1.9451 | 0.0498 | 0.0004 |
| E1024x20-s1 | 1.9661 | 1.9468 | 0.0497 | 0.0027 |
| E1024x20-s2 | 1.9527 | 1.9352 | 0.0468 | 0.0034 |

`E1024x20-s0` is the run from `docs/26`, reused as registered.

## Registered statistics

Ratios are against the 10-epoch GRU curve.

| N | epochs | mean valid | mean test | seed range | spike rate | ledger nJ | GRU nJ at equal BPC | mean ratio | conservative ratio | conservative ≤ 0.5 |
|---|---|---|---|---|---|---|---|---|---|---|
| 128 | 10 | 2.4065 | 2.3624 | 0.0098 | 0.246 | 22.2 | 34.3 | 0.647 | 0.675 | no |
| 128 | 20 | 2.3763 | 2.3338 | 0.0047 | 0.247 | 22.2 | 39.5 | 0.562 | 0.577 | no |
| 256 | 10 | 2.1977 | 2.1703 | 0.0065 | 0.167 | 46.9 | 95.2 | 0.493 | 0.510 | no |
| 256 | 20 | 2.1628 | 2.1343 | 0.0089 | 0.167 | 46.9 | 118.3 | 0.397 | 0.415 | yes |
| 512 | 10 | 2.0571 | 2.0324 | 0.0070 | 0.095 | 96.5 | 218.5 | 0.442 | 0.465 | yes |
| 512 | 20 | 2.0192 | 1.9974 | 0.0070 | 0.093 | 96.2 | 289.7 | 0.332 | 0.358 | yes |
| 1024 | 10 | 1.9895 | 1.9678 | 0.0110 | 0.049 | 194.5 | 384.7 | 0.505 | 0.555 | no |
| 1024 | 20 | 1.9616 | 1.9424 | 0.0116 | 0.049 | 194.4 | 490.7 | 0.396 | 0.435 | yes |

**Gain from the longer schedule.**

| N | 10-epoch mean test | 20-epoch mean test | gain | larger seed range | under-trained by the rule |
|---|---|---|---|---|---|
| 128 | 2.3624 | 2.3338 | 0.0286 | 0.0098 | yes |
| 256 | 2.1703 | 2.1343 | 0.0359 | 0.0089 | yes |
| 512 | 2.0324 | 1.9974 | 0.0350 | 0.0070 | yes |
| 1024 | 1.9678 | 1.9424 | 0.0254 | 0.0116 | yes |

**Trend.** Mean ratio 0.397 at N = 256 and 0.396 at N = 1024: lower by
0.001 against a threshold of 0.05. The ratio does not improve with
size by the rule. It is lowest at 512.

**Learned time constants (descriptive).** Median τ_m is 0.59–0.61 at
128 neurons, 0.66–0.69 at 256, 0.71–0.75 at 512 and 0.91–0.93 at 1024.
At most 1.6% of neurons sit at the lower clamp. The larger layers keep
a slow minority: the 95th percentile is 26–40 characters at 512 and
304–364 at 1024, against about 1 at the two smaller sizes. Per-run
percentiles are in `results/sweep20-results.md`.

## Gates

- **G0 passed:** `E128-s0` at 10 epochs through the new binary gives
  validation 2.40717 and test 2.35782, as recorded.
- **G1, G2 and G2a passed** for every run. **G5** passed before
  training.

## Predictions, scored

| Prediction | Outcome |
|---|---|
| Mean test 2.350–2.360 at 128 | **Miss** — 2.3338, better |
| Mean test 2.155–2.167 at 256 | **Miss** — 2.1343, better |
| Mean test 2.012–2.024 at 512 | **Miss** — 1.9974, better |
| Mean test 1.935–1.955 at 1024 | Hit — 1.9424 |
| Under-trained at 512 and 1024 | Hit |
| Not under-trained at 128 | **Miss** — gain 0.029 |
| Spike rate within 0.01 of the 10-epoch value | Hit |
| Seed range below 0.02 | Hit — at most 0.0116 |
| Mean ratio 0.59–0.65 at 128 | **Miss** — 0.562 |
| Mean ratio 0.43–0.49 at 256 | **Miss** — 0.397 |
| Mean ratio 0.37–0.43 at 512 | **Miss** — 0.332 |
| Mean ratio 0.38–0.44 at 1024 | Hit — 0.396 |
| Conservative ratio ≤ 0.5 at 256, 512, 1024, not at 128 | Hit |
| The ratio does not improve with size by the rule | Hit |
| Every last-epoch gain below 0.003 | **Miss** — `E1024x20-s2` at 0.0034 |

Eight of fifteen missed. Seven of the eight are one error: I expected
the longer schedule to help the small sizes less than the large one.
It helped them as much or more. The 1024 prediction was written
knowing seed 0.

## What it means

- **The 10-epoch recipe was the limit at every size.** All earlier
  SNN results in this project (rungs 3 to 5, the sweep, the Pi
  measurements) used it. Their quality figures are each about 0.03 BPC
  worse than the same model trained for 20 epochs. Comparisons between
  SNN arms trained alike are not affected in any way this run shows.
- **Longer training is free at inference.** Spike rates did not move,
  so ledger cost per character is unchanged and the whole gain goes to
  the ratio.
- **Size does not help the ratio; training does.** The ratio moved by
  about 0.1 at every size and is flat from 256 to 1024.
- **The comparison with the GRU is now uneven.** The GRUs had 10
  epochs. If they gain as much from 20, the ratios return to about
  where they were; if they gain nothing, the conservative ratio is at
  most 0.5 at three quality levels, which is what the frozen margin
  asks on the ledger. Which holds is not known.
- **One 1024-neuron run was still improving** at epoch 20, and all
  twelve may gain from more. Where the SNN stops gaining was not
  found.

## Limits

Ledger only; no measured energy. The Pi measurements (`docs/22`,
`docs/24`) used the 10-epoch models and showed the margin met at no
size; a 0.03 BPC gain would lower those measured ratios but was not
measured. GRU baselines at 10 epochs. Three seeds. One schedule shape,
stretched.

## Deviations from the registration

None.

## Status

No frozen decision changes. `docs/20` stands as the result of its
recipe. Retraining the GRU baselines for 20 epochs is not authorized.
Rung 6 onward remains unauthorized.
