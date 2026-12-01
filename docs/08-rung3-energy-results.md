# 08 — Rung 3 measured energy: results

**Run:** 2026-12-01, 11:55–13:01 EST. Raspberry Pi 5 (4× Cortex-A76, 8 GB,
Debian 13), one thread, powered through an FNIRSI FNB58 meter read from
the Mac over Bluetooth. Protocol:
`docs/07-rung3-energy-preregistration.md` (commits `19f8ecd` and
`b8f1573`, pushed before any timing on the Pi). Driver:
`baselines/pi_energy.py`. Per-run table: `results/rung3-energy.tsv`;
driver output: `results/rung3-energy-run.txt`; raw power samples for every
run: `results/rung3-energy/`. Exported weights: `models/`.

## Registered result

**Measured energy agrees with the ledger's direction.** The SNN costs more
net energy per character than the 64-unit GRU, and the ranges do not
overlap.

| model (f64) | test BPC | chars/s | net power (W) | net µJ/char, mean | range over 3 runs | gross µJ/char |
|---|---|---|---|---|---|---|
| SNN, N=512 | 2.340 | 31,980 | 2.52 | **78.7** | 78.1–79.3 | 187.1 |
| GRU-64 | 2.239 | 66,882 | 2.04 | **30.5** | 29.2–31.4 | 81.5 |
| GRU-128 | 2.021 | 19,748 | 2.09 | 105.9 | 104.3–108.7 | 275.9 |
| GRU-292 | 1.850 | 4,157 | 2.56 | 615.9 | 596.0–627.0 | 1,428.5 |

The SNN costs **2.6 times** the net energy of GRU-64 per character (2.3
times gross) and is 0.10 BPC worse. The ledger said 1.5 times. On this CPU
the SNN is further from the goal than the operation count suggested.

Net = (mean load power − mean idle-before power) × stepping seconds ÷
characters. Idle power was 3.34–3.49 W in these runs.

## Gates

- **E1 passed.** The SNN retrain reproduced validation 2.38271 and test
  2.33961 exactly. The three GRU retrains reproduced their recorded test
  BPC exactly (2.23865, 2.02147, 1.85005).
- **E2 passed.** Each model's test BPC on the Pi matched its Mac
  `infer_bench` value to four decimals: SNN 2.3401; GRUs 2.2386, 2.0215,
  1.8500 in both f64 and f32. The SNN's 2.3401 differs from rung 3's
  recorded 2.3396 because `infer_bench` starts from a zero state at
  character 9,400,000, where rung 3's evaluation stepped from the start of
  the corpus.

## Calibration

One unmetered pass (599,999 characters) per configuration fixed the pass
counts: SNN 18.7 s → 4 passes; GRU-64 9.0 s → 7; GRU-128 30.4 s → 2;
GRU-292 144.3 s → 1; f32 GRU-64 7.4 s → 9; GRU-128 27.2 s → 3; GRU-292
134.9 s → 1. Every metered run stepped for 60–145 s.

## Measured against the ledger

| model | ledger nJ/char | measured net µJ/char | measured ÷ ledger |
|---|---|---|---|
| SNN (registered count, dense readout) | 95.1 | 78.7 | 827 |
| SNN (spike-driven count) | 34.0 | 78.7 | 2,313 |
| GRU-64 | 64.1 | 30.5 | 476 |
| GRU-128 | 238.8 | 105.9 | 443 |
| GRU-292 | 1,191.3 | 615.9 | 517 |

The three GRUs sit at a nearly constant 440–520 times their ledger value,
so the ledger tracks their relative cost well. The SNN sits at 827 times:
this implementation spends about 1.7 times more energy per ledger
operation than the GRUs do. The spike-driven count, which is what
neuromorphic hardware would be charged, is not what a CPU pays.

## Single-precision GRUs (descriptive)

| model (f32) | chars/s | net power (W) | net µJ/char, mean | range | gross µJ/char | f32 ÷ f64 net |
|---|---|---|---|---|---|---|
| GRU-64 | 81,308 | 1.57 | 19.2 | 15.3–21.7 | 63.4 | 0.63 |
| GRU-128 | 22,097 | 1.67 | 75.7 | 72.3–80.2 | 231.4 | 0.72 |
| GRU-292 | 4,446 | 1.89 | 424.8 | 415.4–431.4 | 1,197.0 | 0.69 |

Single precision is only 7–22% faster, but draws about 0.4–0.7 W less, so
most of its saving is power, not time. Against f32 GRU-64 the SNN costs
4.1 times the net energy. The f32 GRU-128 (2.021 BPC) costs the same as
the SNN within the run-to-run range (75.7 against 78.7 µJ, ranges
overlapping) and is 0.32 BPC better.

## Predictions, scored

| Prediction | Outcome |
|---|---|
| Net power 1.0–2.5 W for every configuration | **Miss**, narrowly — SNN 2.52 W and GRU-292 (f64) 2.56 W; the other five are 1.57–2.09 W |
| SNN speed 20,000–60,000 chars/s | Hit — 31,980 |
| GRU-64 (f64) speed 150,000–500,000 chars/s | **Miss** — 66,882. The Pi is 4.7 times slower than the Mac on this model, against 1.6 times on the SNN |
| GRU-292 (f64) speed 10,000–40,000 chars/s | **Miss** — 4,157 |
| SNN costs 2–10 times GRU-64 (f64) net energy | Hit — 2.6 times |
| SNN costs less than GRU-292 (f64) | Hit — 78.7 against 615.9 µJ |
| f32 GRUs cost 0.5–0.9 of f64 | Hit — 0.63, 0.72, 0.69 |
| Measured net energy 100–1,000 times the ledger for every model | Hit against the registered ledger (443–827). Against the SNN's spike-driven count it is 2,313 |
| Run-to-run range under 15% of the mean | **Miss** for one configuration — f32 GRU-64 at 33%; the other six are 1.5–10.4% |

Four of nine missed. The registered comparison went the predicted way;
the GRUs ran several times slower on the Pi than predicted.

## What it means

- **The rung 3 conclusion stands, and is somewhat worse on a CPU.** The
  SNN is beaten on both axes by GRU-64: 0.10 BPC worse at 2.6 times the
  energy. No quality-per-energy advantage exists at this size on this
  hardware.
- **The SNN is not uniformly expensive.** It costs less than the f64
  GRU-128 (78.7 against 105.9 µJ, disjoint ranges) and an eighth of
  GRU-292. Those GRUs are much better models, so this is not a win, but
  the SNN's cost grows with N and spike count where a GRU's grows with H².
- **Power is not constant across models.** Net power ranged from 1.57 W
  to 2.56 W on one thread. Time per character alone would have
  understated the SNN's cost against GRU-64 by about 20%.
- **A CPU does not reward sparsity.** About 45 of 512 neurons spike per
  step, yet the SNN pays the highest energy per ledger operation of any
  model here. The dense per-step state update and the crate's
  per-element indexing dominate. This says nothing about neuromorphic
  hardware and nothing about an optimised sparse CPU kernel; neither was
  measured.

## Limits of this result

- One board, one seed per model. The ranges are measurement
  repeatability, not model variance.
- Whole-board power. Subtracting idle removes only the steady part of the
  SD card, Wi-Fi and regulators.
- Neither implementation is optimised, and not equally so. The GRU's dot
  products are plain loops the compiler may not vectorise (strict
  floating-point order); the SNN's column additions vectorise freely but
  its state update goes through the crate's general path. A tuned build
  of either could move the 2.6 ratio in either direction.
- The meter samples at 4–5 Hz with idle noise of 0.13–0.27 W (standard
  deviation), which is 5–15% of the net power being measured. Gross
  energy per character repeated to within 1.5% for every configuration
  and is the steadier number.

## Deviations from the registration

None in procedure. To record:

- **One invalid run, repeated as registered.** Round 2's f32 GRU-292 run
  failed the idle-stability rule (3.47 W before, 4.12 W after). It was
  repeated once at the end of round 2; the repeat was valid and is the
  round-2 value. The invalid run's net figure (414 µJ/char) would not
  have changed the result.
- **One valid run has a doubtful baseline.** Round 3's f32 GRU-64 run had
  an idle-before of 3.95 W (standard deviation 0.71 W, against 0.13–0.27
  elsewhere), which pulls its net figure down to 15.3 µJ/char. It passed
  every registered validity rule (the rules compare idle before with idle
  after, and 3.95 against 3.46 is within 15%), so it is kept. Its gross
  figure, 63.9 µJ, agrees with the other two rounds (63.2, 63.0). It is
  in the descriptive f32 table, not the registered comparison. A future
  protocol should bound the idle baseline's variance.
- **Idle level differs from the tooling smoke test.** The pre-registration
  quotes a 5.11 W idle from the earlier smoke test; during this run idle
  was 3.3–3.5 W. Each run uses its own idle baseline, so the registered
  statistic is unaffected.
