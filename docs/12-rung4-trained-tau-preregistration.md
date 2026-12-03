# 12 — Rung 4 addendum pre-registration: trained time constants

**Registered:** 2026-12-03 · **Status:** frozen before any of the code
below exists and before any run named here has started. Authorized by
the owner on 2026-12-03 ("add the trained-time-constant experiments").
Governed by `docs/00-frozen-decisions.md`; corpus, split, metric, model,
training and evaluation exactly as `docs/09-rung4-preregistration.md`
except where this file says otherwise.

## Question

Rung 4's descriptive stage trained the membrane time constants on one
seed and got the best SNN numbers in the project (2.052 and 2.132 test
BPC, against 2.207 for the selected fixed resonator). That stage selected
nothing. This addendum makes it a registered comparison: **over three
seeds, does training the operator's time constants beat the selected
fixed resonator, and does it help the resonator too?**

## What exists before this registration

- Everything in `docs/10-rung4-results.md`, including the seed-0 results
  of D-τ (valid 2.07181, test 2.05186) and L-τ (valid 2.15913, test
  2.13189). **Those two results were seen before this file was written.**
  They are reused as seed 0. Seeds 1 and 2 are fresh, and their mean is
  reported beside every 3-seed mean.
- No code that trains a resonator's parameters. No resonator has been
  trained with anything but fixed `ρ` and `ω`.

## Choices made here

All mine, closed from this commit on:

1. The reference is the fixed resonator (arm R: 3-seed mean test 2.2070,
   seed range 0.0047, mean validation 2.2388), because it is rung 4's
   registered selection.
2. A third arm, **R-τ**, is added. Without it a win for trained LIF time
   constants over the fixed resonator would compare a trained operator
   with a fixed one and say nothing about which operator to train.
3. The outcome of this addendum **replaces rung 4's selection** for rungs
   5 and 6 if an arm beats R by the rule below. Making these arms
   registered is what makes them eligible.
4. The clamp on trained LIF time constants stays [0.6, 512], although it
   bound in the seed-0 runs: seed 0 is reused and the arm must be one
   arm. The clamp remains a stated limit of the result.

## Arms (N = 512, one-hot, three seeds each)

| arm | starts as | trained beside the weights |
|---|---|---|
| **D-τ** | arm D: LIF, τ_m = 8 everywhere | `log τ_m` per neuron, clamped to τ_m ∈ [0.6, 512] |
| **L-τ** | arm L: LIF, τ_m log-spaced 1–64 | the same |
| **R-τ** | arm R: resonator, decay τ log-spaced 1–64, periods 2–64 shuffled | `log τ_j` (with `ρ_j = exp(−1/τ_j)`), clamped to τ_j ∈ [0.1, 512], and `ω_j`, clamped to [0, π] |

D-τ and L-τ are exactly rung 4's stage 2. In R-τ the block stays a
damped rotation `ρ[[cos ω, −sin ω],[sin ω, cos ω]]` with coupling
`(1 − ρ, 0)`; only `ρ` and `ω` move. `ω = 0` is a plain leaky integrator
with no synaptic filter, so training can remove the rotation. The
resonator has no second time constant to stay clear of, so its lower
clamp is 0.1 and not 0.6.

Trained operator parameters use the same Adam, schedule and learning
rate as the weights and are inside the gradient-norm clip, as in stage
2. The gradients with respect to `ρ_j` and `ω_j` are the chain rule
through the six block and coupling entries. `g_in` is calibrated per arm
and seed as in rung 4 (the initial model equals the fixed arm's, so the
calibrated values equal rung 4's). Parameter counts: D-τ and L-τ
290,331; R-τ 290,843; against 289,819 for the fixed arms.

**No per-arm tuning**, as rung 4.

## Runs

Eight new runs: the regression check, D-τ and L-τ seeds 1 and 2, R-τ
seeds 0–2. Two chains of 12 threads run concurrently on the M5 Max (18
cores): chain A is the regression check, then D-τ s1, L-τ s1, D-τ s2,
L-τ s2; chain B is R-τ s0–s2 and starts alongside the regression check.
If gate G0 fails, every run is void. Expected: about three hours.

## Gates (a failed gate voids the arm; G0 or G1 failing voids the run)

- **G0 — regression.** D-τ seed 0, re-run through the extended code,
  reproduces rung 4's validation 2.07181 and test 2.05186 to 5e-5.
- **G1.** Untrained model with a zero readout scores log2(27).
- **G2.** For every trained model, mirror and crate emit identical
  spikes over training characters 0–20,000.
- **G4 — resonator gradients.** Unit tests before any training: the
  analytic derivatives of the six entries with respect to `log τ` and
  `ω` match central finite differences to 1e-8; a short training run
  moves `τ` and `ω`, keeps them inside the clamps, and leaves the mirror
  matching the crate.

## Registered outcome

For arm X ∈ {D-τ, L-τ, R-τ}: **difference** := (3-seed mean test BPC of
X) − 2.2070. X **differs from the resonator** iff |difference| > 0.01
and |difference| > the larger of X's seed range and 0.0047.

**Selection carried to rungs 5 and 6:** the arm with the lowest 3-seed
mean validation BPC among the three, if it is better than R by the rule
on test. Otherwise R is kept.

**Position on the ledger (reported, not the goal test).** The GRU
frontier at cost `c` is the interpolation, linear in `log c`, between
GRU-64 (64.1 nJ, 2.236) and GRU-128 (238.8 nJ, 2.018). An arm is
**ahead of the ledger frontier** iff its 3-seed mean test BPC is more
than 0.01 below the frontier at its registered cost. The frozen win
criterion (a two-fold margin at three GRU sizes) is not tested here.

## Reported with every arm

Per-seed and mean validation and test BPC, seed range, the fresh-seed
(1, 2) mean, spike rate, last-epoch gain, both ledgers. For the trained
parameters: the 5th, 25th, 50th, 75th and 95th percentiles of τ, the
fraction of neurons within 1% of each clamp, and for R-τ the same
percentiles of the period `2π/ω` and the fraction with `ω` at 0 or π.

## Predictions (stated before running; misses will be recorded)

- **D-τ**: 3-seed mean test 2.03–2.08; better than R by the rule.
- **L-τ**: 2.11–2.16; better than R by the rule; worse than D-τ by more
  than 0.04.
- **R-τ**: 2.05–2.15; better than R by the rule, by at least 0.05.
- **D-τ is selected.** R-τ lands within 0.05 of it.
- At least a quarter of neurons end within 1% of the lower clamp in
  every D-τ and L-τ run. In R-τ the median τ ends below 2 (it starts at
  8) and fewer than 10% of neurons end at the 0.1 clamp.
- R-τ's rotation mostly survives: fewer than a quarter of neurons end
  with a period beyond 64 characters or `ω` at 0.
- Seed range below 0.03 in every arm; test spike rate 0.05–0.15 in
  every run.
- The fresh-seed mean of D-τ and of L-τ is within 0.03 of its seed 0.
- D-τ is ahead of the ledger frontier. L-τ and R-τ are not.

## Not in this addendum

No fixed fast-neuron control (a shared τ_m of 0.6, untrained), no
resonator without rotation as a fixed arm, no trained synaptic time
constant, no lower LIF clamp, no change of size, learning rate or
training length, no Legendre arm. The first two would say whether the
gain needs training at all and whether the fixed resonator's gain is the
rotation; they are the natural next controls and are not authorized
here. Measured energy for a newly selected arm is owed before any cost
claim.
