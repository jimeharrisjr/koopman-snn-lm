# 21 — Measured energy of the size sweep: pre-registration

**Registered:** 2026-12-10 · **Status:** frozen before any arm-E model,
GRU-32 or GRU-292 has run on the Raspberry Pi. Authorized by the owner
on 2026-12-10 as part of the size sweep
(`docs/19-size-sweep-preregistration.md`, "Measured energy").

## Question

Measured at the wall on a Raspberry Pi 5, what fraction of a GRU's
energy does the adopted SNN cost at equal test BPC, at each of the four
sizes? The operations ledger says 0.44 to 0.65
(`docs/20-size-sweep-results.md`).

## What exists before this registration

- The sweep's ledger results (`docs/20`).
- Earlier Pi sessions (`docs/17`): trained LIF arm D-τ at 512 neurons,
  84.6 µJ per character at about 30,200 characters per second; GRU-64
  30.8 µJ; GRU-128 102.4 µJ.
- Mac runs of `infer_bench` on the eight models below, to fix the
  reference scores. They also showed Mac speeds, in characters per
  second: SNN 260,930 / 108,293 / 52,128 / 24,925 at N = 128 / 256 /
  512 / 1024; GRU 1,108,190 / 321,754 / 76,829 / 12,647 at hidden 32 /
  64 / 128 / 292. The predictions were written knowing this.

## Configurations

Seed 0 of each model, f64, one thread.

| name | model | Mac reference test BPC |
|---|---|---|
| `snn-E128` | arm E, 128 neurons | 2.3578 |
| `snn-E256` | arm E, 256 neurons | 2.1723 |
| `snn-E512` | arm E, 512 neurons (`E-s0` of `docs/18`) | 2.0332 |
| `snn-E1024` | arm E, 1024 neurons | 1.9682 |
| `gru32` | GRU-32 | 2.4957 |
| `gru64` | GRU-64 | 2.2386 |
| `gru128` | GRU-128 | 2.0215 |
| `gru292` | GRU-292 | 1.8500 |

Instrument, host, procedure, validity rules (including the 0.4 W bound
on idle-before standard deviation), gate E2 and the net and gross
statistics are exactly those of
`docs/11-rung4-energy-preregistration.md`: passes calibrated to at
least 60 s of stepping, 30 s idle, the run, 30 s cooldown, three rounds
in table order with round 2 reversed, an invalid run repeated once at
the end of its round. Driver: `baselines/pi_energy6.py`. The SNN is
loaded by the new `snn-e` kind of `infer_bench` (τ_s = 0.25, clamp
0.3), which was checked on the Mac against the trained scores.

## Registered statistics

1. **Per model:** characters per second, net power, net µJ per
   character (mean and range over valid runs), gross µJ per character,
   test BPC.
2. **Measured equal-quality ratio, per SNN size.** The GRU curve is log
   net energy linear in test BPC between adjacent GRU sizes, using this
   session's measurements and each GRU's seed-0 score. The ratio is the
   SNN's mean net energy divided by the curve's energy at the SNN's
   score.
3. **Measured margin at a size:** met iff the ratio is at most 0.5.
   This is one seed per model, so it is the frozen margin without its
   seed bands.
4. **Ledger against measurement:** for each of the eight models,
   measured net µJ divided by ledger nJ.

## Predictions (stated before any of these Pi runs)

- Net µJ per character: `snn-E128` 12–22; `snn-E256` 33–48; `snn-E512`
  80–92; `snn-E1024` 190–380. `gru32` 6–12; `gru292` 450–800. `gru64`
  and `gru128` within 10% of 30.8 and 102.4.
- Measured ratio 0.7–1.1 at N = 128, 256 and 512, and above 1.1 at
  N = 1024. **The measured margin is met at no size.**
- The measured-to-ledger factor is higher for every SNN than for the
  GRU of nearest quality: this CPU does not reward sparse additions the
  way the ledger does.
- Every range under 15% of its mean. At most two invalid runs.

## Limits

As `docs/11`. Whole-board power at the USB-C input, on a general
CPU with scalar f64 code for both model kinds; this is not a
neuromorphic or event-driven target. One seed per model.

## Cost

24 measurements, about 70 minutes.
