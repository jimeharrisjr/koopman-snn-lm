# 15 — Measured energy of the trained-operator arms: pre-registration

**Registered:** 2026-12-03 · **Status:** frozen before the trained
resonator or D-τ seeds 1 and 2 have run on the Raspberry Pi. Authorized
by the owner on 2026-12-03 ("run the open items and carry the trained
LIF arm forward"). It pays the debt in
`docs/14-rung4-trained-tau-results.md` (the trained resonator's measured
energy) and measures the carried arm on all three of its seeds.

## What exists before this registration

- `docs/13-rung4-energy-results.md`: on the Pi, `Dtau-s0` cost 85.2 µJ
  per character net and sat on the measured GRU frontier; the fixed
  resonator cost 117.5.
- Mac runs of `infer_bench` on the four models below, to fix the
  reference scores. They also showed speeds: trained resonator 42,238
  characters per second, D-τ 53,393–54,438. The predictions were written
  knowing this.

## Configurations

| name | model | Mac reference test BPC |
|---|---|---|
| `snn-Rtau` | `Rtau-s0`, trained resonator | 2.0394 |
| `snn-Dtau-s0` | `Dtau-s0`, trained LIF | 2.0517 |
| `snn-Dtau-s1` | `Dtau-s1` | 2.0424 |
| `snn-Dtau-s2` | `Dtau-s2` | 2.0423 |
| `gru64` | GRU-64, seed 0, f64 | 2.2386 |
| `gru128` | GRU-128, seed 0, f64 | 2.0215 |

Instrument, host, inference paths, procedure, validity rules (including
the 0.4 W bound on idle-before standard deviation), gate E2 and the net
and gross statistics are exactly those of
`docs/11-rung4-energy-preregistration.md`: three rounds in table order,
round 2 reversed.

## Registered statistics

The frontier is defined as in `docs/11`: test BPC linear in the log of
net energy between GRU-64 and GRU-128 as measured in this session; a
model is ahead iff more than 0.01 BPC below it, behind iff more than
0.01 above it or costlier than GRU-128, otherwise on it.

1. **Trained resonator:** its position, from `snn-Rtau`.
2. **Trained LIF, the carried arm:** its position, from the mean test
   BPC and the mean net energy of the three D-τ seeds. Each seed's own
   position is reported beside it.
3. **Ratio:** `snn-Rtau` net energy over the D-τ mean.

## Predictions (stated before any of these Pi runs)

- `snn-Rtau`: 24,000–27,000 characters per second, 100–118 µJ per
  character, 1.2–1.4 times the D-τ mean. **Behind** the frontier, or on
  it only if its energy lands below GRU-128's.
- Each D-τ seed: 82–89 µJ per character. The arm is **on** the frontier
  (expected about 0.007 below it); seeds 1 and 2 individually may read
  "ahead" by a hair.
- GRU-64 and GRU-128 within 10% of the earlier session today (29.5 and
  101.6 µJ).
- Every range under 15% of its mean; no invalid runs.

## Limits

As `docs/11`. One GRU seed against three SNN seeds; the SNN spread is
model variance plus repeatability, the GRU's is repeatability only.
