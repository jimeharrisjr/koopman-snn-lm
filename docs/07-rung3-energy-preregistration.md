# 07 — Rung 3 measured energy: pre-registration

**Registered:** 2026-12-01 · **Status:** frozen before any timing or power
number has been taken on the Raspberry Pi for these models. Run authorized
by the owner on 2026-12-01 ("install rust on the Pi and run the rung 3
energy measurement"). This closes the gap recorded in
`docs/05-rung3-preregistration.md` and fixes the "instrument for measuring
board power" item of `docs/00-frozen-decisions.md`.

## Question

The frozen decisions call for joules per character on one Raspberry Pi,
CPU only, for both models: (load power − idle power) × run time ÷
characters. It is confirmatory. Rung 3's operations ledger said the SNN
costs about 1.5 times the 64-unit GRU. Does measured energy on a real CPU
point the same way?

## Instrument and host

- **Host:** Raspberry Pi 5 Model B (4× Cortex-A76, 8 GB), Debian 13,
  kernel 6.12.75, governor `ondemand`, desktop session logged in, all as
  found. Rust 1.100.1 installed per-user for this run.
- **Instrument:** FNIRSI FNB58 inline USB meter in the Pi's USB-C power
  feed, read from the Mac over Bluetooth LE at about 4–5 samples per
  second (`fnb58 measure`, the owner's `fnb58-power` skill). It measures
  **whole-board power**, not CPU power.
- What existed before this registration: the meter tooling, with one smoke
  test (four cores of `yes` for 20 s: 8.68 W against 5.11 W idle). The
  benchmark binary was built on the Pi but has not been run there.

## Models

Rung 3 did not save weights. The seed-0 models are retrained on the Mac by
the same code and settings and exported:

- SNN `S-onehot-s0` (`src/bin/export3.rs`); recorded test BPC 2.3396.
- GRU hidden 64, 128, 292, lr0 0.003, seed 0
  (`baselines/gru_export.py`); recorded test BPC 2.2386, 2.0215, 1.8500.

**Gate E1.** The SNN retrain must reproduce its recorded validation and
test BPC to 5e-5 (training is deterministic at a fixed thread count). A GRU
retrain that does not reproduce its recorded test BPC to 5e-4 is still
used, with its own BPC reported and the difference stated.

## Inference paths (both plain Rust, one thread, no BLAS, same compiler)

- **SNN:** `kdmd_snn::Network::step` with the trained weights, exactly as
  rung 3 evaluated it (f64), plus the spike-driven readout and softmax.
- **GRU, f64 — the registered comparison:** `src/gru.rs`, PyTorch's GRU
  equations in plain loops, same precision as the SNN.
- **GRU, f32 — descriptive:** the same code in single precision, which is
  what a deployment would use.

`src/bin/infer_bench.rs` steps a model from a zero state through
characters [9,400,000, 10,000,000) — 599,999 steps per pass — and scores
the test split. It reports characters stepped and seconds spent in the
stepping loop.

**Gate E2.** On the Pi each model's test BPC must match its Mac value to
1e-4 (f32: 1e-3).

## Procedure

1. One unmetered pass per configuration on the Pi fixes `passes` =
   the smallest count giving a stepping time of at least 60 s.
2. Three rounds over the seven configurations, one at a time, nothing else
   running: SNN, GRU-64, GRU-128, GRU-292 (f64), then GRU-64, GRU-128,
   GRU-292 (f32). Round 2 runs the list in reverse order.
3. Each measurement: 30 s idle baseline, the run, 30 s cooldown.
4. A run is **valid** iff the tool reports no problem (no Bluetooth
   dropout, no sample gap over 2 s, idle before and after within 15%,
   command succeeded) and `vcgencmd get_throttled` is `0x0` afterwards. An
   invalid run is repeated once at the end of its round; if still invalid
   it is reported as invalid and excluded.

## Registered statistic

For each run: **net joules per character** = (mean load power − mean
idle-before power) × stepping seconds ÷ characters stepped. Gross joules
per character (mean load power × stepping seconds ÷ characters) is
reported beside it. Per configuration: mean and range over its valid runs.

**Registered comparison:** SNN against GRU-64 (f64), the GRU nearest the
SNN in quality (2.236 against 2.342 BPC). Measured energy **agrees with
the ledger's direction** iff the SNN's net joules per character are higher
than GRU-64's and the two ranges do not overlap. If the ranges overlap the
result is "no measurable difference"; if the SNN is lower with disjoint
ranges it **disagrees**.

Also reported: characters per second, the ratio of measured net energy to
the ledger value for each model, and the same table against the f32 GRUs.

## What this can and cannot show

- It measures these implementations on this CPU. The crate's inference
  path is not optimised (per-element matrix indexing, a dense state update
  every step) and neither is the GRU's (plain loops). A neuromorphic
  ledger assumes hardware where a silent synapse costs nothing; a CPU does
  not work that way.
- Whole-board power includes the SD card, Wi-Fi and regulators. Subtracting
  idle removes their steady part only.
- One seed per model; the spread reported is measurement repeatability, not
  model variance.

## Predictions (stated before any Pi timing; misses will be recorded)

- Net power of a one-thread run is 1.0–2.5 W for every configuration, so
  energy per character tracks time per character.
- Speeds on the Pi: SNN 20,000–60,000 characters per second; GRU-64 (f64)
  150,000–500,000; GRU-292 (f64) 10,000–40,000.
- **The SNN costs more net energy per character than GRU-64 (f64), by a
  factor of 2 to 10** — agreeing with the ledger's direction but by more
  than its 1.5×.
- The SNN costs less than GRU-292 (f64).
- f32 GRUs cost 0.5–0.9 of their f64 versions.
- Measured net energy is 100 to 1,000 times the ledger value for every
  model.
- Run-to-run range within a configuration is under 15% of its mean.
