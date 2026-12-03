# 13 — Rung 4 measured energy: results

**Run:** 2026-12-03, 17:02–17:38 EST. Raspberry Pi 5, one thread, FNIRSI
FNB58 meter read from the Mac over Bluetooth. Protocol:
`docs/11-rung4-energy-preregistration.md` (commit `49faaa0`, pushed
before any rung-4 model ran on the Pi). Driver:
`baselines/pi_energy4.py`. Per-run table: `results/rung4-energy.tsv`;
driver output: `results/rung4-energy-run.txt`; raw power samples:
`results/rung4-energy/`.

## Registered result

**The resonator SNN costs more than GRU-64 and is behind the measured
GRU frontier.**

| model (f64) | test BPC | chars/s | net power (W) | net µJ/char, mean | range over 3 runs | gross µJ/char |
|---|---|---|---|---|---|---|
| **SNN, resonator (R-s0)** | 2.205 | 23,462 | 2.76 | **117.5** | 115.0–120.3 | 264.1 |
| SNN, log-spaced (rung 3) | 2.340 | 31,864 | 2.57 | 80.6 | 78.6–82.8 | 189.0 |
| GRU-64 | 2.239 | 66,811 | 1.97 | 29.5 | 29.0–29.9 | 81.5 |
| GRU-128 | 2.021 | 19,722 | 2.01 | 101.6 | 98.9–103.0 | 274.8 |
| SNN, trained τ (Dtau-s0) — descriptive | 2.052 | 30,263 | 2.58 | 85.2 | 82.7–86.7 | 196.9 |

1. **Against GRU-64: costs more.** 117.5 against 29.5 µJ per character,
   ranges disjoint: **4.0 times** the energy for 0.033 BPC better.
2. **Against the frontier: behind.** The resonator's energy is above
   GRU-128's (117.5 against 101.6, ranges disjoint), and GRU-128 is 0.18
   BPC better. On this CPU the resonator is dominated by a GRU.

Rung 4's quality gain was real, but it was bought with energy: the
resonator costs 1.46 times the log-spaced SNN on the Pi, where the
ledger said 1.10 times.

## Descriptive: the trained-τ model

`Dtau-s0` costs 85.2 µJ per character, 1.06 times the log-spaced SNN.
The measured GRU frontier at that energy is 2.053 BPC; the model scores
2.052. **It is on the frontier** (0.001 below it, inside the ±0.01
band). This is one seed from a descriptive stage. It is the first SNN
in the project that a measured GRU does not beat on both axes.

## Gates and validity

- **E2 passed.** Every model's test BPC on the Pi matched its Mac
  reference to four decimals.
- All 15 metered runs were valid: no tool problem, `throttled=0x0`,
  idle-before standard deviation 0.13–0.25 W against the new 0.4 W
  bound. No repeats were needed. Idle power was 3.35–3.49 W.
- Pass counts from calibration: resonator 3, log-spaced 4, GRU-64 7,
  GRU-128 2, trained-τ 3. Every metered run stepped for 59–77 s. The
  trained-τ runs (59.2–60.0 s) fell just under the 60 s target that
  calibration (20.0 s per pass) had met.

## Measured against the ledger

| model | ledger nJ/char | measured net µJ/char | measured ÷ ledger |
|---|---|---|---|
| SNN, resonator | 105.0 | 117.5 | 1,119 |
| SNN, log-spaced | 95.1 | 80.6 | 847 |
| SNN, trained τ | 95.2 | 85.2 | 895 |
| GRU-64 | 64.1 | 29.5 | 460 |
| GRU-128 | 238.8 | 101.6 | 426 |

The resonator pays more per ledger operation than any other model. It
runs through the crate's general per-neuron operator and coupling path
and emits 67 spikes per step against 45, and its net power is 0.19 W
higher. The ledger undercounts it on this implementation.

## Against rung 3's session

The three repeated models reproduced rung 3's figures: log-spaced SNN
80.6 against 78.7 µJ (+2.4%), GRU-64 29.5 against 30.5 (−3.3%), GRU-128
101.6 against 105.9 (−4.0%). Speeds agreed within 0.4%.

## Predictions, scored

| Prediction | Outcome |
|---|---|
| Resonator 20,000–27,000 chars/s; log-spaced 30,000–34,000 | Hit — 23,462 and 31,864 |
| Resonator 95–125 µJ, 1.2–1.5 times the log-spaced SNN | Hit — 117.5, 1.46 times |
| Resonator costs 3–4.5 times GRU-64 | Hit — 4.0 times |
| Resonator behind the frontier, within 20% of GRU-128's cost | Hit — behind; 1.16 times GRU-128 |
| Repeated models within 15% of rung 3 | Hit — 2.4%, 3.3%, 4.0% |
| Trained-τ within 10% of log-spaced, on or ahead of the frontier | Hit — 5.7% above; on the frontier |
| Every range under 15% of its mean | Hit — 2.9–5.2% |

All seven hit. They were written after the Mac had shown the resonator
to be 28% slower than the LIF models, as the pre-registration states, so
they were not hard predictions.

## What it means

- **The fixed resonator is not a step toward the goal on a CPU.** It
  beat GRU-64 on quality and loses to GRU-128 on both axes.
- **The trained-τ direction is the one that reaches the frontier.** It
  keeps the LIF path's cost and gains 0.29 BPC over the log-spaced SNN.
  Whether that holds over seeds is what
  `docs/12-rung4-trained-tau-preregistration.md` tests; whether it holds
  on the Pi for the arm that addendum selects is owed after it.
- **Cost on this CPU follows the code path, not the ledger.** Two SNNs
  with the same ledger structure differ by 1.46 times.

## Limits

One board, one seed per model; ranges are measurement repeatability.
Whole-board power. Unoptimised implementations on both sides; the
resonator's path through the crate is the least specialised of the
three SNNs, so part of its cost is implementation and could be
recovered by a dedicated kernel. Nothing here measures hardware that
charges per spike, where the resonator's ledger position (44.0 nJ
spike-driven against GRU-64's 64.1) is better.

## Deviations from the registration

- None in procedure.
- A synthetic-data smoke run of unrelated training code used about ten
  Mac cores during round 1's first measurement. The Mac only reads the
  meter; that run's sampling showed no gap and it passed every validity
  rule.
