# 19 — Size sweep of the adopted operator: pre-registration

**Registered:** 2026-12-10 · **Status:** frozen before any sweep code
exists and before any model of a size other than 512 has been built.
Authorized by the owner on 2026-12-10 ("let's do your three
recommendations before rung 5"). This is not a ladder rung. It tests the
frozen win margin, which asks for a result at several quality levels,
where every SNN so far has been one size.

## Question

At equal test BPC, what fraction of a GRU's ledger energy does the
adopted SNN cost, and how does that fraction change with size?

## What exists before this registration

- Arm E at 512 neurons, three seeds (`docs/18`): 2.0313, 2.0365, 2.0295
  test BPC, mean 2.0324, spike rate 0.095, ledger 96.5 nJ per character.
- GRU baselines at hidden 64, 128 and 292, three seeds each
  (`results/rung3-gru.tsv`): mean test BPC 2.236, 2.018, 1.850; ledger
  64.1, 238.8, 1,191.3 nJ.
- No SNN at any other size, and no GRU smaller than 64.

## Models

**SNN.** Arm E exactly as in `docs/16`: LIF blocks, shared initial
τ_m = 8, `log τ_m` trained per neuron, τ_s = 0.25, lower clamp 0.3;
one-hot input, dense recurrent weights, softmax readout off membrane
potential. Sizes **N = 128, 256, 512, 1024**, seeds 0, 1, 2.

- N = 512 is not retrained: the three `E-s*` runs of `docs/18` are used.
- Every training setting is rung 4's and is the same at every size:
  input gain calibrated to a spike rate of 0.1 at initialisation,
  truncated BPTT window 64, 64 streams, Adam, learning rate 0.01 with
  the registered schedule, gradient-norm clip 1.0, 10 epochs. **Nothing
  is tuned per size.**

**GRU-32.** A GRU with hidden size 32, trained by `baselines/gru.py`
under rung 3's procedure: learning rates 0.001 and 0.003 on seed 0,
then seeds 1 and 2 at the one with the lower seed-0 validation BPC. It
is needed because the smallest SNN is expected to score worse than
GRU-64, outside the existing GRU range. Seed 0 is then retrained with
`baselines/gru_export.py` to save weights for the Pi.

| model | parameters | ledger MACs per character | ledger additions |
|---|---|---|---|
| SNN, N neurons | N² + 54N + 27 (+ N time constants) | 32N | (1 + spikes per step) × N |
| GRU, hidden H | 3H² + 114H + 27 | 3H² + 30H | 3H |

## Gates

- **G0.** `E-s0` retrained at N = 512 through the sweep binary must
  reproduce the recorded validation 2.056841975121863 and test
  2.0312552500047523 to 5e-5. Runs proceed alongside it; a failure
  voids them.
- **G1.** Every untrained model scores log2(27) BPC.
- **G2.** Every trained model's mirror emits the same spikes as the
  crate.
- **G5.** `cargo test` passes before training.

## Registered statistics

All on the operations ledger (4.5 pJ per multiply-accumulate, 0.9 pJ
per addition).

1. **Per size:** 3-seed mean validation and test BPC, seed range, spike
   rate, ledger nJ per character.
2. **Equal-quality cost ratio, per size.** The GRU curve is log energy
   linear in test BPC between adjacent GRU sizes (32, 64, 128, 292), as
   in `docs/05`. The ratio is the SNN's ledger energy divided by the
   GRU curve's energy at the SNN's BPC. If the SNN's BPC lies outside
   the GRU range, that is stated and no ratio is given.
   - *Mean ratio:* SNN 3-seed mean against GRU 3-seed means.
   - *Conservative ratio:* the SNN's worst seed against a GRU curve
     built from each size's best seed.
3. **Win margin at a size:** met iff the conservative ratio is at most
   0.5. This is the frozen margin applied at one quality level. The
   frozen decision asks for three levels.
4. **Trend:** "the ratio improves with size" iff the mean ratio at
   N = 1024 is lower than at N = 256 by more than 0.05.
5. **Matched-parameter comparison (descriptive).** The frozen meaning of
   "matched" is equal parameter count. Pairs: N = 512 against GRU-292
   (290,331 and 289,107 parameters), N = 256 against GRU-128 (79,643
   and 63,771), N = 128 against GRU-64 (23,451 and 19,611). For each:
   BPC difference and ledger ratio. No GRU exists at N = 1024's
   1,104,923 parameters; none is trained here.
6. **Learned time constants per size:** τ_m percentiles and the share
   within 1% of either clamp.

**Measured energy.** Seed 0 of each SNN size and seed 0 of each GRU
size will be measured on the Raspberry Pi under a separate
registration, written after training (it needs the Mac reference
scores) and before any of these models runs on the Pi.

## Predictions (stated before any run)

- Test BPC: N = 128 in 2.24–2.38; N = 256 in 2.10–2.20; N = 1024 in
  1.90–2.00. GRU-32 in 2.40–2.55.
- Seed range below 0.03 and spike rate in 0.05–0.2 at every size.
- Mean ratio: 0.35–0.50 at N = 128, 256 and 512; 0.45–0.65 at N = 1024.
- The conservative margin is met at N = 256 and N = 512, and **not** at
  N = 1024.
- **The ratio does not improve with size.** The SNN's recurrent
  additions grow as rate × N², and it needs about four times a GRU's
  width for the same score, so the square term returns at large N.
  When recommending this sweep I told the owner the advantage "should
  grow with size". Working the numbers for this registration does not
  support that, and the prediction recorded here is the opposite.
- At matched parameters the SNN is worse on BPC in all three pairs, by
  0.05–0.25, and cheaper on the ledger in all three.
- Median τ_m in 0.6–1.2 at every size, with fewer than 20% of neurons
  at the lower clamp.
- At least one N = 1024 run has a last-epoch gain above 0.003 (not
  converged in 10 epochs).

## What is not done

No per-size tuning of learning rate, epochs, calibration target or
window. No size above 1024, so the quality level set by GRU-292 (1.850)
is probably not reached and the margin stays untested there. No
token-dependent decay (rung 5) and no compression (rung 6). No change
to the frozen decisions follows automatically from any result here.

## Cost

About 2–2.5 hours per N = 1024 run, 5–15 minutes per smaller run, 30
minutes for G0: about 6 hours in two chains of 12 threads on the M5
Max. GRU-32: four short runs.
