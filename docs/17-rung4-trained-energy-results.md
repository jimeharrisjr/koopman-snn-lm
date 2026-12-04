# 17 — Measured energy of the trained-operator arms: results

**Run:** 2026-12-03, 20:40–21:29 EST. Raspberry Pi 5, one thread, FNIRSI
FNB58 meter. Protocol:
`docs/15-rung4-trained-energy-preregistration.md` (commit `c244a61`,
pushed before any of these models ran on the Pi). Driver:
`baselines/pi_energy5.py`. Per-run table: `results/rung4t-energy.tsv`;
driver output: `results/rung4t-energy-run.txt`; raw samples:
`results/rung4t-energy/`.

## Registered result

| model (f64) | test BPC | chars/s | net power (W) | net µJ/char, mean | range over 3 runs | frontier at its energy | position |
|---|---|---|---|---|---|---|---|
| SNN, trained resonator (Rtau-s0) | 2.039 | 25,567 | 2.67 | 104.4 | 101.6–106.9 | — | **behind** |
| SNN, trained LIF, seed 0 | 2.052 | 30,174 | 2.56 | 84.8 | 84.0–85.2 | 2.056 | on (−0.004) |
| SNN, trained LIF, seed 1 | 2.042 | 30,196 | 2.53 | 83.6 | 81.5–86.1 | 2.058 | ahead (−0.016) |
| SNN, trained LIF, seed 2 | 2.042 | 30,792 | 2.63 | 85.5 | 84.3–86.4 | 2.054 | ahead (−0.012) |
| **SNN, trained LIF, 3-seed mean** | **2.045** | | | **84.6** | 81.5–86.4 | 2.056 | **ahead (−0.0105)** |
| GRU-64 | 2.239 | 66,847 | 2.06 | 30.8 | 30.3–31.3 | | |
| GRU-128 | 2.021 | 19,733 | 2.02 | 102.4 | 98.4–104.7 | | |

1. **Trained resonator: behind.** Its mean energy is above GRU-128's
   (104.4 against 102.4 µJ, ranges overlapping) and it is 0.018 BPC
   worse. In practice it sits at the GRU-128 point and loses on quality.
2. **Trained LIF, the carried arm: ahead by the registered rule, by
   0.0005.** Its mean is 0.0105 BPC below the measured frontier, against
   a threshold of 0.01. That margin is smaller than the measurement can
   support: moving GRU-128's energy across its own run-to-run range
   moves the frontier by about 0.006. The fair reading is **level with
   the GRU frontier on this CPU**, the same as the one-seed result in
   `docs/13-rung4-energy-results.md`, now over three seeds.
3. **Ratio.** The trained resonator costs 1.23 times the trained LIF
   arm, for 0.006 BPC. This supports the owner's choice of the LIF arm.

The trained LIF arm costs 2.75 times GRU-64 and is 0.19 BPC better; it
costs 0.83 of GRU-128 and is 0.024 BPC worse.

## Gates and validity

- **E2 passed** for all six models.
- 18 scheduled runs, **two invalid** under the idle-variance rule added
  in `docs/11`: `gru64` in rounds 1 and 3 had idle-before standard
  deviations of 0.70 and 0.53 W against the 0.4 W bound (the idle
  baseline was 3.96 and 3.65 W where every other run saw 3.34–3.50).
  Both were repeated once at the end of their round, as registered, and
  the repeats were valid. Without the rule, GRU-64's mean would have
  been 27.0 µJ and not 30.8, and the frontier would have moved against
  the SNN by about 0.02 BPC at the LIF arm's energy. The rule did what
  it was added for.
- No throttling. Idle power 3.34–3.50 W in valid runs.

## Predictions, scored

| Prediction | Outcome |
|---|---|
| Trained resonator 24,000–27,000 chars/s, 100–118 µJ, 1.2–1.4 times D-τ | Hit — 25,567; 104.4; 1.23 |
| Trained resonator behind the frontier | Hit |
| Each D-τ seed 82–89 µJ | Hit — 83.6–85.5 |
| D-τ arm on the frontier, about 0.007 below it | **Miss** by the letter — 0.0105 below, which reads "ahead" |
| GRUs within 10% of the earlier session | Hit — +4.4% and +0.8% |
| Every range under 15% of its mean | Hit — 1.4–6.1% |
| No invalid runs | **Miss** — two, both repeated validly |

## What it means

- The carried arm has now been measured on every seed. An SNN built on
  the Koopman layer matches a GRU of the same quality for energy on a
  commodity CPU, with an implementation that pays about twice the GRU's
  energy per ledger operation. It does not beat it there.
- The gap between "ahead by 0.125 BPC on the ledger" and "level on the
  Pi" is now the main thing between this project and its goal on real
  hardware. It is an engineering gap in the inference path, not a
  modelling one.

## Limits

One board; one GRU seed against three SNN seeds; whole-board power;
unoptimised implementations on both sides. The frontier is two GRU
points joined by a line in log energy.

## Deviations from the registration

None.
