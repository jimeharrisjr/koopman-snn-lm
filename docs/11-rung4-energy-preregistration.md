# 11 — Rung 4 measured energy: pre-registration

**Registered:** 2026-12-03 · **Status:** frozen before any rung-4 model
has been timed or metered on the Raspberry Pi. Run authorized by the
owner on 2026-12-03 ("do the raspberry pi test"). This pays the debt
recorded in `docs/09-rung4-preregistration.md` and
`docs/10-rung4-results.md`: the selected resonator arm's measured energy
is owed before any cost claim is made for it.

## Question

Rung 4 selected the resonator operator: 2.207 test BPC, better than the
64-unit GRU's 2.236. The operations ledger charges it 104.6 nJ per
character against the GRU's 64.1. On the Raspberry Pi 5, **what does the
resonator SNN cost per character, and where does it sit against the
measured GRU points?**

## What exists before this registration

- Rung 3's measurement (`docs/08-rung3-energy-results.md`): log-spaced
  SNN 78.7 µJ per character net, GRU-64 30.5, GRU-128 105.9 (all f64).
- Rung 4's trained weights, saved by the registered run
  (`models/rung4/`, local).
- `infer_bench` extended to load them, and run **on the Mac** once per
  model to fix the reference scores for gate E2. Those Mac runs also
  showed speeds: resonator 39,309 characters per second against 54,568
  for the log-spaced SNN and 54,069 for the trained-τ model. The
  predictions below were written knowing this.
- Nothing from rung 4 has run on the Pi.

## Instrument, host, inference paths

As `docs/07-rung3-energy-preregistration.md`: Raspberry Pi 5, one thread,
FNIRSI FNB58 in the USB-C feed read from the Mac over Bluetooth,
whole-board power; `src/bin/infer_bench.rs` stepping each model from a
zero state through characters [9,400,000, 10,000,000) and scoring the
test split. The SNNs run through `kdmd_snn::Network::step` in f64; the
GRUs through `src/gru.rs` in f64.

## Configurations

| name | model | Mac reference test BPC |
|---|---|---|
| `snn-R` | rung 4 `R-s0`, resonator — **the registered model** | 2.2054 |
| `snn-L` | rung 3 `S-onehot-s0`, log-spaced | 2.3401 |
| `gru64` | GRU-64, seed 0, f64 | 2.2386 |
| `gru128` | GRU-128, seed 0, f64 | 2.0215 |
| `snn-Dtau` | rung 4 `Dtau-s0`, trained time constants — **descriptive** | 2.0517 |

The two GRUs and the log-spaced SNN are measured again in this session
and not taken from rung 3, because idle power and ambient conditions
differ between days. No f32 runs and no GRU-292.

**Gate E2.** On the Pi each model's test BPC must match its Mac
reference to 1e-4.

## Procedure

As rung 3: one unmetered pass per configuration fixes the pass count
(smallest giving at least 60 s of stepping); three rounds over the five
configurations in the order of the table, round 2 reversed; each
measurement is 30 s idle, the run, 30 s cooldown; one at a time, nothing
else running.

A run is **valid** iff the tool reports no problem, `vcgencmd
get_throttled` is `0x0` afterwards, and — new in this protocol, as rung
3's write-up recommended — the idle-before standard deviation is at most
0.4 W. An invalid run is repeated once at the end of its round; if still
invalid it is excluded and reported.

## Registered statistics

Net joules per character = (mean load power − mean idle-before power) ×
stepping seconds ÷ characters stepped; gross beside it; mean and range
over valid runs per configuration.

1. **Against GRU-64.** The resonator SNN **costs more** than GRU-64 iff
   its net mean is higher and the ranges do not overlap; **costs less**
   iff lower with disjoint ranges; otherwise "no measurable difference".
2. **Against the measured GRU frontier.** With `E` the mean net energy
   and `Q` the Pi test BPC, the frontier at `E_R` is the interpolation of
   `Q` linear in `log E` between GRU-64 and GRU-128 as measured in this
   session. The resonator is **ahead of the frontier** iff its BPC is
   more than 0.01 below it, **behind** iff more than 0.01 above it,
   otherwise **on** it. If `E_R` is above GRU-128's energy, it is behind.

Also reported: characters per second, net power, measured-to-ledger
ratio, and statistic 2 for `snn-Dtau` (descriptive: one seed, from a
descriptive stage, selecting nothing).

## Predictions (stated before any Pi run; misses will be recorded)

- `snn-R` runs at 20,000–27,000 characters per second on the Pi; `snn-L`
  at 30,000–34,000.
- `snn-R` costs 95–125 µJ per character net: 1.2–1.5 times `snn-L`,
  more than the ledger's 1.10 times.
- **The resonator costs more than GRU-64**, by a factor of 3 to 4.5.
- **The resonator is behind the measured frontier.** Its cost is within
  20% of GRU-128's, which is 0.18 BPC better.
- `snn-L`, `gru64` and `gru128` each land within 15% of their rung 3 net
  means (78.7, 30.5, 105.9 µJ).
- `snn-Dtau` costs within 10% of `snn-L` and is **on or ahead of** the
  frontier.
- Every valid run-to-run range is under 15% of its mean.

## What this can and cannot show

As rung 3: these implementations on this CPU, whole-board power, one
seed per model, repeatability and not model variance. The resonator goes
through the crate's general per-neuron operator and coupling path, the
LIF models through `lif_hetero`; a speed difference between them is
partly implementation. Nothing here measures hardware that charges per
spike.
