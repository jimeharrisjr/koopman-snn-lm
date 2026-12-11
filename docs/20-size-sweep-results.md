# 20 — Size sweep of the adopted operator: results

**Run:** 2026-12-10, 19:08–23:24 EST, M5 Max, two chains of 12 threads.
Protocol: `docs/19-size-sweep-preregistration.md` (commit `dd268c5`,
pushed before the sweep code existed). Code: `src/bin/sweep.rs`,
`baselines/run_gru32.sh`. Generated report: `results/sweep-results.md`;
per-run rows: `results/sweep-arms.tsv`, `results/sweep-gru.tsv`; logs:
`results/sweep-log-a.txt`, `results/sweep-log-b.txt`,
`results/sweep-gru-log.txt`.

## Answer

At equal test BPC the adopted SNN costs **between 0.44 and 0.65 of a
GRU's ledger energy** across the four sizes. The frozen win margin (at
most half, beyond seed bands) is **met at one size of four** (N = 512)
and missed by 0.01 at N = 256. The frozen decision asks for three
quality levels, so **the win margin is not met**. The ratio does not
improve with size.

## Gates

- **G0 passed.** E seed 0 at N = 512 through the sweep binary: valid
  2.05684, test 2.03126, equal to the recorded values.
- **G1, G2 passed** for every run. **G5:** `cargo test` passed before
  training.

## Registered statistics

Ledger: 4.5 pJ per multiply-accumulate, 0.9 pJ per addition, nJ per
character. Test BPC is the 3-seed mean.

| N | parameters | valid BPC | test BPC | seed range | spike rate | spikes per step | SNN ledger | GRU ledger at equal BPC | mean ratio | conservative ratio | margin (≤ 0.5) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 128 | 23,451 | 2.4065 | 2.3624 | 0.0098 | 0.246 | 31.5 | 22.2 | 34.3 | 0.647 | 0.675 | not met |
| 256 | 79,643 | 2.1977 | 2.1703 | 0.0065 | 0.167 | 42.7 | 46.9 | 95.2 | 0.493 | 0.510 | not met |
| 512 | 290,331 | 2.0571 | 2.0324 | 0.0070 | 0.095 | 48.5 | 96.5 | 218.5 | 0.442 | 0.465 | **met** |
| 1024 | 1,104,923 | 1.9895 | 1.9678 | 0.0110 | 0.049 | 50.0 | 194.5 | 384.7 | 0.505 | 0.555 | not met |

**Trend.** Mean ratio 0.493 at N = 256 and 0.505 at N = 1024: by the
registered rule the ratio does not improve with size.

**GRU baselines** (3 seeds; GRU-32 is new, at learning rate 0.003):

| model | parameters | test BPC by seed | mean | ledger nJ |
|---|---|---|---|---|
| GRU-32 | 6,747 | 2.4957, 2.4880, 2.4858 | 2.4898 | 18.2 |
| GRU-64 | 19,611 | 2.2386, 2.2362, 2.2332 | 2.2360 | 64.1 |
| GRU-128 | 63,771 | 2.0215, 2.0129, 2.0185 | 2.0176 | 238.8 |
| GRU-292 | 289,107 | 1.8500, 1.8435, 1.8555 | 1.8497 | 1,191.3 |

**Matched parameters (descriptive).**

| SNN | GRU | parameters | SNN test | GRU test | SNN worse by | ledger ratio |
|---|---|---|---|---|---|---|
| N = 128 | GRU-64 | 23,451 and 19,611 | 2.3624 | 2.2360 | 0.126 | 0.35 |
| N = 256 | GRU-128 | 79,643 and 63,771 | 2.1703 | 2.0176 | 0.153 | 0.20 |
| N = 512 | GRU-292 | 290,331 and 289,107 | 2.0324 | 1.8497 | 0.183 | 0.08 |

At equal parameter count the GRU is better on quality at every size,
and the gap widens with size. The SNN is far cheaper per character at
equal parameters; the equal-quality ratio above is the fair comparison.

## Per-seed results

| run | valid | test | spike rate | epoch 9→10 gain |
|---|---|---|---|---|
| E128-s0 | 2.4072 | 2.3578 | 0.247 | 0.0011 |
| E128-s1 | 2.3983 | 2.3619 | 0.257 | −0.0004 |
| E128-s2 | 2.4141 | 2.3676 | 0.234 | 0.0027 |
| E256-s0 | 2.2008 | 2.1723 | 0.168 | 0.0026 |
| E256-s1 | 2.1952 | 2.1725 | 0.167 | 0.0043 (not converged) |
| E256-s2 | 2.1971 | 2.1660 | 0.166 | 0.0038 (not converged) |
| E512-s0 | 2.0568 | 2.0313 | 0.092 | 0.0020 |
| E512-s1 | 2.0593 | 2.0365 | 0.096 | 0.0042 (not converged) |
| E512-s2 | 2.0553 | 2.0295 | 0.097 | 0.0029 |
| E1024-s0 | 1.9921 | 1.9695 | 0.050 | 0.0032 (not converged) |
| E1024-s1 | 1.9929 | 1.9725 | 0.050 | 0.0037 (not converged) |
| E1024-s2 | 1.9836 | 1.9614 | 0.047 | 0.0030 |

Test standard error is 0.0030 for every run. The N = 512 rows are the
`docs/18` runs, not retrained.

## Learned time constants

| N | median τ_m (3 seeds) | 75th percentile | 95th percentile | within 1% of the lower clamp |
|---|---|---|---|---|
| 128 | 0.65–0.69 | 0.74–0.84 | 0.95–1.04 | 0–0.8% |
| 256 | 0.72–0.75 | 0.87–0.88 | 1.12–1.25 | 0–0.4% |
| 512 | 0.79–0.82 | 1.02–1.08 | 15.2–26.6 | 0–0.4% |
| 1024 | 1.02–1.05 | 6.9–12.3 | 99.8–103.5 | 0 |

No neuron is at the upper clamp in any run. Per-run percentiles are in
`results/sweep-results.md`.

## Predictions, scored

| Prediction | Outcome |
|---|---|
| Test BPC at N = 128 in 2.24–2.38 | Hit — 2.3624 |
| Test BPC at N = 256 in 2.10–2.20 | Hit — 2.1703 |
| Test BPC at N = 1024 in 1.90–2.00 | Hit — 1.9678 |
| GRU-32 in 2.40–2.55 | Hit — 2.4898 |
| Seed range below 0.03 at every size | Hit — 0.0065 to 0.0110 |
| Spike rate in 0.05–0.2 at every size | **Miss** — 0.246 at N = 128 and 0.049 at N = 1024 |
| Mean ratio 0.35–0.50 at N = 128, 256, 512 | **Miss** at N = 128 (0.647); hit at 256 (0.493) and 512 (0.442) |
| Mean ratio 0.45–0.65 at N = 1024 | Hit — 0.505 |
| Conservative margin met at N = 256 and 512, not at 1024 | **Miss** at N = 256 (0.510); hit at 512 and 1024 |
| The ratio does not improve with size | Hit, but for a different reason than the one registered (below) |
| At matched parameters the SNN is worse by 0.05–0.25 and cheaper, all three pairs | Hit — 0.126, 0.153, 0.183 |
| Median τ_m in 0.6–1.2, fewer than 20% at the lower clamp | Hit |
| At least one N = 1024 run not converged | Hit — two of three |

Three of thirteen missed.

## What it means

**The SNN sits at about half a GRU's ledger cost, not clearly below
it.** Over a range of 0.4 BPC the ratio stays between 0.44 and 0.65.
The margin was frozen at one half, and the result lands on that line.
The N = 512 result that motivated the sweep was the best point on the
curve.

**The ledger grows linearly with size, which the registration got
wrong.** I predicted that the recurrent additions would grow as
rate × N². They do not: training lowers the spike rate as the layer
grows, and the number of spikes per character levels off near 50
(31.5, 42.7, 48.5, 50.0). Each doubling of N doubles the ledger cost,
almost exactly.

**The ratio fails to improve because quality gains shrink.** Doubling N
bought 0.192 BPC from 128 to 256, 0.138 from 256 to 512, and 0.065 from
512 to 1024. The GRU's gains shrink more slowly. So each SNN doubling
buys less against a GRU curve that keeps its slope.

**The N = 1024 figure is probably pessimistic.** Two of three runs were
still improving at epoch 10, and a quarter of the neurons kept time
constants far above the rest (75th percentile 7 to 12 characters, 95th
near 100, against a median of 1.0). The initial value is 8, so many of
these neurons have moved little or towards slow. Nothing was tuned per
size, as registered, so this sweep does not say what a 1024-neuron
layer can reach with a longer schedule.

**The smallest size is the least efficient.** At N = 128 the trained
spike rate rose to 0.25 from the calibrated 0.1, and the layer reaches
only 2.36 BPC, a level the GRU reaches cheaply.

## Limits

- The ledger counts operations. It is not measured energy. The two
  earlier Pi sessions put the trained LIF arm level with the measured
  GRU frontier where the ledger put it well ahead. The Pi measurement
  of these models is registered separately
  (`docs/21-size-sweep-energy-preregistration.md`).
- One training recipe at every size. The GRUs had a learning-rate
  search of two values; the SNNs had none.
- No SNN reaches GRU-292's 1.850, so the margin is untested there.
- The equal-quality GRU cost is an interpolation between four GRU
  sizes.

## Deviations

- Run time was 4.3 hours against an estimate of about 6.
- During the first minutes of the sweep, unrelated `kdmd-snn` test runs
  shared the CPU. This affects run time only; results are deterministic
  given the seed, as G0 confirms.
- The "parameters" column in `results/sweep-results.md` counts the N
  trained time constants (N² + 55N + 27).

## Status

The sweep changes no frozen decision. The operator stays arm E. Rung 5
onward remains unauthorized.
