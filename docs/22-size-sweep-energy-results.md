# 22 — Measured energy of the size sweep: results

**Run:** 2026-12-10 23:30 – 2026-12-11 00:35 EST. Raspberry Pi 5, one
thread, FNIRSI FNB58 meter. Protocol:
`docs/21-size-sweep-energy-preregistration.md` (commit `15ebaa3`,
pushed before any of these models ran on the Pi). Driver:
`baselines/pi_energy6.py`. Per-run table: `results/sweep-energy.tsv`;
driver output: `results/sweep-energy-run.txt`; raw samples:
`results/sweep-energy/`.

## Answer

Measured at the wall, the SNN costs **0.66, 0.77, 0.91 and 1.10 times**
a GRU of equal test BPC at 128, 256, 512 and 1024 neurons. **The
half-cost margin is met at no size.** The SNN is cheaper than the GRU
at the three smaller sizes and dearer at the largest, and its advantage
shrinks steadily as it grows.

## Registered result

| model (seed 0, f64) | test BPC | chars/s | net power (W) | net µJ/char, mean | range over 3 runs | gross µJ/char |
|---|---|---|---|---|---|---|
| SNN, 128 neurons | 2.3578 | 182,920 | 2.12 | 11.61 | 11.35–11.76 | 30.4 |
| SNN, 256 neurons | 2.1723 | 71,069 | 2.36 | 33.18 | 31.60–34.04 | 80.5 |
| SNN, 512 neurons | 2.0332 | 29,530 | 2.56 | 86.55 | 83.99–89.06 | 200.4 |
| SNN, 1024 neurons | 1.9682 | 14,840 | 2.87 | 193.64 | 186.40–200.48 | 421.7 |
| GRU-32 | 2.4957 | 195,111 | 1.90 | 9.75 | 9.54–9.99 | 26.8 |
| GRU-64 | 2.2386 | 66,908 | 1.99 | 29.74 | 28.97–30.61 | 80.2 |
| GRU-128 | 2.0215 | 19,747 | 2.01 | 101.91 | 96.99–106.10 | 271.7 |
| GRU-292 | 1.8500 | 4,167 | 2.44 | 584.49 | 578.94–590.68 | 1,393.6 |

**Measured equal-quality ratio.**

| SNN size | test BPC | SNN net µJ | GRU net µJ at equal BPC | measured ratio | ledger ratio (`docs/20`) | margin (≤ 0.5) |
|---|---|---|---|---|---|---|
| 128 | 2.3578 | 11.61 | 17.73 | 0.655 | 0.647 | not met |
| 256 | 2.1723 | 33.18 | 43.32 | 0.766 | 0.493 | not met |
| 512 | 2.0332 | 86.55 | 95.36 | 0.908 | 0.442 | not met |
| 1024 | 1.9682 | 193.64 | 175.37 | 1.104 | 0.505 | not met |

**Ledger against measurement.** Measured net energy per ledger unit
(µJ measured per µJ on the ledger):

| model | ledger nJ/char | measured net µJ/char | factor |
|---|---|---|---|
| SNN, 128 | 22.2 | 11.61 | 523 |
| SNN, 256 | 46.9 | 33.18 | 707 |
| SNN, 512 | 96.5 | 86.55 | 897 |
| SNN, 1024 | 194.5 | 193.64 | 996 |
| GRU-32 | 18.2 | 9.75 | 536 |
| GRU-64 | 64.1 | 29.74 | 464 |
| GRU-128 | 238.8 | 101.91 | 427 |
| GRU-292 | 1,191.3 | 584.49 | 491 |

The SNN ledger figures are 3-seed means; the measurement is seed 0.

## Gates and validity

- **E2 passed** for all eight models: every Pi score equals its Mac
  reference to four decimals.
- 24 scheduled runs, **one invalid**: `gru32` in round 3 had an
  idle-before standard deviation of 0.57 W against the 0.4 W bound. It
  was repeated once at the end of the round, as registered, and the
  repeat was valid.
- No throttling. Idle power 3.29–3.47 W in valid runs.

## Predictions, scored

| Prediction | Outcome |
|---|---|
| SNN 128: 12–22 µJ | **Miss** — 11.61, just below |
| SNN 256: 33–48 µJ | Hit — 33.18 |
| SNN 512: 80–92 µJ | Hit — 86.55 |
| SNN 1024: 190–380 µJ | Hit — 193.64 |
| GRU-32: 6–12 µJ | Hit — 9.75 |
| GRU-292: 450–800 µJ | Hit — 584.49 |
| GRU-64 and GRU-128 within 10% of 30.8 and 102.4 | Hit — −3.4% and −0.5% |
| Ratio 0.7–1.1 at 128, 256, 512 | **Miss** at 128 (0.655); hit at 256 and 512 |
| Ratio above 1.1 at 1024 | Hit — 1.104 |
| Measured margin met at no size | Hit |
| Measured-to-ledger factor higher for every SNN than for the GRU of nearest quality | Hit — 523 against 464; 707 against 464; 897 against 427; 996 against 427 |
| Every range under 15% of its mean | Hit — 1.9% to 8.9% |
| At most two invalid runs | Hit — one |

Two of thirteen missed, both because the smallest SNN did better than
predicted.

## What it means

- **On this CPU the SNN's advantage is real only when it is small.**
  The 128-neuron layer costs two thirds of an equal-quality GRU, on the
  meter as on the ledger. It is the first measured point in this
  project where the SNN is clearly cheaper than the GRU at equal
  quality. The quality there is low (2.36 BPC).
- **The implementation loses ground as the layer grows.** A GRU costs
  about the same measured energy per ledger operation at every size
  (427 to 536). The SNN starts at the same figure (523 at 128 neurons)
  and almost doubles (996 at 1024). The ledger ratio stays near one
  half across sizes; the measured ratio climbs from 0.66 to 1.10.
- **The cause is not established.** A plausible one is memory: the
  dense recurrent matrix in f64 is 131 kB at 128 neurons and 8.4 MB at
  1024, and a spike reads a scattered column of it. Net power also
  rises with size (2.12 to 2.87 W), which fits heavier memory traffic.
  This was not tested here.
- **Both readings agree that the margin is not met.** The ledger meets
  it at one size; the meter at none.

## Limits

One board, one seed per model, whole-board power at the USB-C input,
scalar f64 code for both model kinds on a general CPU. This is not a
neuromorphic or event-driven target. The GRU curve is four points
joined by lines in log energy.

## Deviations from the registration

None.

## Status

No frozen decision changes. The operator stays arm E. Rung 5 onward
remains unauthorized.
