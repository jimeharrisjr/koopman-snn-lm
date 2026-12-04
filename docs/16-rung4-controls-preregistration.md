# 16 — Rung 4 controls: pre-registration

**Registered:** 2026-12-03 · **Status:** frozen before any of the code
below exists and before any run named here has started. Authorized by
the owner on 2026-12-03 ("run the open items"). These are the three
items `docs/14-rung4-trained-tau-results.md` left open. Governed by
`docs/00-frozen-decisions.md`; corpus, split, metric, model, training
and evaluation exactly as `docs/09-rung4-preregistration.md` except
where this file says otherwise.

**These arms select nothing.** The owner fixed the operator for rungs 5
and 6 on 2026-12-03 (trained LIF, D-τ; see the frozen decisions). The
controls say why it works and whether its clamp costs anything.

## Questions and arms (N = 512, one-hot, seeds 0–2 each)

| arm | what it is | question |
|---|---|---|
| **F** — fixed fast | LIF, τ_m = 0.6 for every neuron, nothing trained but the weights | Is a fast neuron enough, with no training of the operator? |
| **T** — transplant | LIF with the 512 time constants D-τ seed 0 **ended** with, held fixed; weights trained from scratch | Is the gain the learned spectrum, or learning it together with the weights? |
| **Z** — no rotation | Arm R with `ω = 0` for every neuron: a leaky integrator, decay τ log-spaced 1–64, coupling `1 − ρ`, no synaptic filter, nothing trained but the weights | Was the fixed resonator's rung-4 gain over log-spaced LIF the rotation, or the missing filter? |
| **E** — lower clamp | D-τ with the synaptic time constant cut from 0.5 to 0.25 and the lower clamp on τ_m cut from 0.6 to 0.3 | Does D-τ's binding clamp cost quality? |

Choices of mine, closed from this commit on:

- **Arm T is an addition.** The open item was the fixed fast arm, "to
  show whether training is needed at all". Arm F cannot show that alone:
  D-τ learns a fast majority *and* a slow tail, so if F falls short the
  cause could be the missing tail or the missing training. T holds the
  whole learned spectrum and removes only the training.
- T's time constants are written to `results/rung4b-dtau-s0-taus.txt`
  from the saved seed-0 model and used for all three seeds. For seeds 1
  and 2 they are a spectrum learned under a different initialisation.
- Arm E changes two things, because the clamp exists only to keep τ_m
  clear of τ_s: it cannot be lowered past 0.5 without moving τ_s. A gain
  in E is therefore "a faster synapse and a lower clamp", not the clamp
  alone.
- `g_in` is calibrated per arm and seed to an initial spike rate of 0.1,
  as everywhere in rung 4. No per-arm tuning.

## Runs

Thirteen: a regression check and twelve arms. Chain A: the check, then
F and T interleaved by seed. Chain B: Z and E interleaved by seed. Both
chains use 12 threads and run concurrently on the M5 Max; chain B starts
alongside the check. If gate G0 fails every run is void. Expected: about
3.5 hours.

## Gates

- **G0 — regression.** D-τ seed 2, re-run through the extended code,
  reproduces validation 2.06620 and test 2.04132 to 5e-5.
- **G1, G2** as rung 4, for every run.
- **G5 — the arms are what they claim.** Unit tests before training:
  arm Z's blocks equal arm R's with `ω = 0` and its second state
  variable stays exactly zero; arm T's operator equals the saved D-τ
  seed-0 operator entry for entry; an arm-E model has τ_s = 0.25, its
  mirror matches the crate after a short training run, and its trained
  τ_m stays in [0.3, 512].

## Registered comparisons

"X differs from Y" iff |difference of 3-seed mean test BPC| > 0.01 and
> the larger of the two arms' seed ranges. References: D-τ 2.0458
(range 0.0105), R 2.2070 (0.0047), L 2.3425 (0.0188).

1. **F against D-τ.** If F is worse: a fast neuron alone is not enough.
2. **T against D-τ.** If no measurable difference: the gain is the
   spectrum, and it could be fixed in advance. If T is worse: learning
   the spectrum with the weights matters.
3. **Z against R** and **Z against L.** If Z does not differ from R,
   rotation contributed nothing measurable to rung 4's result; Z against
   L is then the effect of removing the synaptic filter.
4. **E against D-τ.** If E is better, the clamp (with its synapse) costs
   quality, and that is flagged to the owner; nothing is re-selected
   here.

Reported with every arm as before: per-seed and mean BPC, seed range,
spike rate, last-epoch gain, both ledgers; for E the τ_m percentiles and
the fraction within 1% of each clamp. Arm Z's second state variable is
identically zero, so its ledger is given both as implemented (5N) and as
the one-state neuron it is (2N).

## Predictions (stated before running; misses will be recorded)

- **F** is worse than D-τ, landing at 2.10–2.22.
- **T** shows no measurable difference from D-τ (within 0.02).
- **Z** shows no measurable difference from R (within 0.03) and is
  better than L by the rule.
- **E** shows no measurable difference from D-τ. Its median τ_m ends at
  0.4–1.2 and fewer than 20% of its neurons end at the 0.3 clamp.
- Seed range below 0.03 and test spike rate 0.05–0.2 in every arm.

## Not in these controls

No trained synaptic time constant, no trained F or Z, no resonator
transplant, no change of size or training length, no energy
measurement.
