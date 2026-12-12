# 30 — GRU baselines at 20 epochs: results

**Run:** 2026-12-12, 11:15–12:10 EST, M5 Max. Protocol:
`docs/29-gru-20-epochs-preregistration.md` (commit `d1ed113`, pushed
before the training script was changed; script in `8c6d0a4`). Per-run
table: `results/gru20.tsv`; log: `results/gru20-log.txt`; generated
report: `results/gru20-results.md` (from `baselines/gru20_report.py`).

## Answer

**The GRUs were under-trained at 10 epochs too.** Twenty epochs lower
their test BPC by 0.013 to 0.025.

With both models at 20 epochs the SNN costs **0.63, 0.46, 0.41 and
0.48** of an equal-quality GRU's ledger energy at 128, 256, 512 and
1024 neurons. The conservative ratio is at most 0.5 at **two of four
sizes** (256 and 512). **The ledger margin is not met at three quality
levels.** The 1024-neuron size misses narrowly, at 0.511.

Most of the improvement reported in `docs/28` came from comparing a
longer-trained SNN with shorter-trained GRUs. With training matched,
the ratios are 0.01 to 0.03 better than the 10-epoch sweep of
`docs/20`, and the picture is the same.

## GRU results, 20 epochs

| hidden | chosen rate | 10-epoch mean test | 20-epoch mean test | 20-epoch seed range | gain | larger seed range | under-trained by the rule |
|---|---|---|---|---|---|---|---|
| 32 | 0.003 | 2.4898 | 2.4659 | 0.0113 | 0.0239 | 0.0113 | yes |
| 64 | 0.003 | 2.2360 | 2.2109 | 0.0054 | 0.0251 | 0.0055 | yes |
| 128 | 0.003 | 2.0176 | 1.9951 | 0.0040 | 0.0225 | 0.0085 | yes |
| 292 | 0.003 | 1.8497 | 1.8362 | 0.0073 | 0.0134 | 0.0120 | yes |

Every last-epoch gain is at most 0.0003. Per-seed values are in
`results/gru20-results.md`.

## Equal-quality ledger ratio, both models at 20 epochs

| N | SNN mean test | SNN ledger nJ | GRU nJ at equal BPC | mean ratio | conservative ratio | margin (≤ 0.5) |
|---|---|---|---|---|---|---|
| 128 | 2.3338 | 22.2 | 35.0 | 0.634 | 0.651 | not met |
| 256 | 2.1343 | 46.9 | 102.3 | 0.459 | 0.477 | met |
| 512 | 1.9974 | 96.2 | 235.4 | 0.409 | 0.421 | met |
| 1024 | 1.9424 | 194.4 | 407.2 | 0.477 | 0.511 | not met |

**The three readings of the mean ratio side by side.**

| N | both at 10 epochs (`docs/20`) | SNN 20, GRU 10 (`docs/28`) | both at 20 epochs |
|---|---|---|---|
| 128 | 0.647 | 0.562 | 0.634 |
| 256 | 0.493 | 0.397 | 0.459 |
| 512 | 0.442 | 0.332 | 0.409 |
| 1024 | 0.505 | 0.396 | 0.477 |

**Trend.** Mean ratio 0.459 at N = 256 and 0.477 at N = 1024. The
ratio does not improve with size by the rule.

**Matched parameters (descriptive).**

| SNN | GRU | SNN parameters | GRU parameters | SNN test | GRU test | SNN worse by | ledger ratio |
|---|---|---|---|---|---|---|---|
| 128 | 64 | 23,451 | 19,611 | 2.3338 | 2.2109 | 0.123 | 0.346 |
| 256 | 128 | 79,643 | 63,771 | 2.1343 | 1.9951 | 0.139 | 0.196 |
| 512 | 292 | 290,331 | 289,107 | 1.9974 | 1.8362 | 0.161 | 0.081 |

## Gate

**G0 passed:** the changed script at 10 epochs reproduces GRU-32 seed 0
exactly (validation 2.5372066318178073, test 2.495719946770768).

## Predictions, scored

| Prediction | Outcome |
|---|---|
| Every size chooses rate 0.003 | Hit |
| GRU gain 0.008–0.025 at each size | **Miss** at hidden 64 (0.0251, by 0.0001); hit at the other three |
| GRUs gain less than the SNN did | Hit — 0.013–0.025 against 0.025–0.036 |
| Under-trained at 128 and 292 | Hit |
| Mean ratio 0.57–0.66, 0.41–0.47, 0.35–0.42, 0.42–0.50 | Hit, all four — 0.634, 0.459, 0.409, 0.477 |
| Conservative ≤ 0.5 at 256 and 512, above at 128 | Hit |
| Conservative at 1024 within 0.03 of 0.5 | Hit — 0.511 |
| The ratio does not improve with size | Hit |
| SNN worse at matched parameters by 0.10–0.20 | Hit — 0.123, 0.139, 0.161 |
| Every GRU last-epoch gain below 0.002 | Hit |

One of ten missed, narrowly.

## What it means

- **The standing result holds with training matched.** On the ledger
  the SNN costs a little under half an equal-quality GRU from 256 to
  1024 neurons and about two thirds at 128. The frozen margin, half or
  less beyond seed bands at three levels, is met at two.
- **The SNN gained slightly more from longer training than the GRU**
  (about 0.03 against 0.02 BPC), which is worth 0.01 to 0.03 on the
  ratio. It is not enough to change a verdict.
- **A small last-epoch gain did not mean converged, for either
  model.** Under a decaying schedule both stop improving as the rate
  falls. The GRUs' last-epoch gains at 10 epochs were near 0.0006 and
  they still gained 0.02 from a longer schedule. The same may be true
  at 20 epochs; it was not tested.
- **The bottleneck is unchanged: quality per neuron.** At equal
  parameters the SNN is 0.12 to 0.16 BPC behind the GRU, and the gap
  widens with size.

## Limits

Ledger only. The Pi measurements (`docs/22`, `docs/24`) used 10-epoch
models and found the margin met at no size; given both models gain
similar amounts from longer training, those ratios would be expected
to move little, but that was not measured. Three seeds. No SNN reaches
the large GRU's quality. One schedule shape.

## Deviations from the registration

None.

## Status

No frozen decision changes. The operator stays arm E. Rung 6 onward
remains unauthorized.
