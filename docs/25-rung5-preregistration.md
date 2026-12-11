# 25 — Rung 5 (token-dependent decay) and the 1024-neuron schedule check: pre-registration

**Registered:** 2026-12-11 · **Status:** frozen before any rung 5 code
exists and before any model below has been built. Authorized by the
owner on 2026-12-11 ("run rung 5 and the 1024 side check").

Two parts. Part A is ladder rung 5. Part B is a side check from
`docs/20-size-sweep-results.md` and is not a rung.

# Part A — Rung 5: token-dependent decay

## Question

The ladder's rung 5: "Token-dependent decay. Diagonal `A(u)` against
threshold-only." Does letting the current character set each neuron's
membrane decay improve test BPC over the adopted operator, where the
character acts only through the additive input and the threshold?

The plan of record gives what would falsify the idea: the gain over
threshold-only is inside the seed band.

## Arms

**E, threshold-only (the baseline).** The adopted operator, unchanged.
Not retrained: the three `E256-s*` runs of `docs/20` and the three
`E-s*` runs at 512 neurons of `docs/18`.

**A, token-dependent decay.** Arm E with one change: each neuron has a
membrane time constant per character, τ_m[u][j], 27 per neuron where
arm E has one. At step t, neuron j's block is the closed-form LIF
propagator for τ_m[u_t][j], where u_t is the character read at step t.
The synaptic time constant stays 0.25 for every character.

- The block stays diagonal (per neuron) and linear in the state for
  each character, as the ladder's wording requires.
- **Koopman rule.** Every block entry comes from the crate's closed-form
  LIF construction, built once per character. Nothing is recomputed
  here.
- **Initialisation.** τ_m[u][j] = 8 for every character and neuron. At
  initialisation arm A is arm E exactly: same weights from the same
  seed, same spikes, same input-gain calibration.
- **Training.** `log τ_m[u][j]` is trained by the same Adam, learning
  rate and gradient clip as arm E's `log τ_m[j]`, with the same clamps
  (0.3 and 512).
- Everything else is arm E's and rung 4's: one-hot input, dense
  recurrent weights, readout, truncated BPTT window 64, 64 streams,
  learning rate 0.01 with the registered schedule, gradient-norm clip
  1.0, 10 epochs, input gain calibrated to a spike rate of 0.1.

Sizes **N = 256 and 512**, seeds 0, 1, 2: six runs.

| arm | parameters | ledger operations per character |
|---|---|---|
| E | N² + 54N + 27, + N time constants | 32N multiply-accumulates, (1 + spikes per step) × N additions |
| A | N² + 54N + 27, + 27N time constants | the same: the character selects coefficients, it adds no arithmetic |

Arm A has 8.4% more parameters than E at N = 256 and 4.6% more at 512.

## A departure, and the gates that cover it

`kdmd_snn::Network` at the pinned revision has one fixed operator, so
it cannot step arm A. Arm A is therefore scored by the in-repository
mirror, where every earlier reported number came from stepping the
crate. Gates:

- **G0.** `E256-s0` retrained through the rung 5 binary reproduces the
  recorded validation 2.20075804902959 and test 2.172268316804705 to
  5e-5 (`results/sweep-arms.tsv`). This
  shows the code changes left arm E untouched.
- **G1.** Every untrained model scores log2(27) BPC.
- **G2a.** Scoring arm E by the mirror gives the same BPC as scoring
  it by the crate, to 1e-12, on `E256-s0`.
- **G2b.** For each trained arm A model and each of the 27 characters
  u: on a sequence that repeats u for 2,000 steps, the mirror emits
  the same spikes as a crate network built from τ_m[u]. On such a
  sequence arm A has a fixed operator, so the crate can step it.
- **G2c (test).** An untrained arm A model, stepped through the
  token-dependent path, emits the same spikes as the crate on mixed
  text.
- **G3 (test).** With all 27 time constants of each neuron equal, the
  27 per-character gradients of arm A sum to arm E's gradient for that
  neuron, to 1e-9.
- **G5.** `cargo test` passes before training.

## Registered statistics

1. **Per arm and size:** 3-seed mean validation and test BPC, seed
   range, spike rate.
2. **The rung's test.** By the project's rule, A differs from E at a
   size iff the absolute difference of 3-seed mean test BPC is above
   0.01 and above the larger of the two seed ranges. **Rung 5 passes
   iff A is better than E by this rule at both sizes.** Otherwise the
   idea is falsified as registered: the gain is inside the seed band.
3. **Selection.** If rung 5 passes, arm A is the registered selection
   for rung 6. If not, the operator stays arm E. Either way the owner
   decides, and nothing further runs without authorization.
4. **Ledger.** Equal-quality cost ratio against the GRU curve, mean
   and conservative, and the win margin, exactly as in `docs/19`.
5. **Learned time constants (descriptive).** For each character, the
   median over neurons of τ_m[u][j]; and per neuron, the ratio of its
   largest to its smallest τ_m across characters.

## Predictions (stated before any code)

- A is better than E by the rule at both sizes: by 0.010–0.040 at
  N = 512 and by 0.010–0.050 at N = 256. **Rung 5 passes.** I hold
  this at little better than even odds: the median neuron already has
  a time constant under one character, where the decay has little to
  act on.
- Seed range below 0.03 and spike rate in 0.05–0.25 for arm A.
- The space character has the shortest median τ_m of the 27 at both
  sizes (a word boundary flushes state).
- The median neuron's largest τ_m across characters is at least twice
  its smallest.
- Ledger: the conservative margin is met at N = 512 and at N = 256.
- At least two arm A runs have a last-epoch gain above 0.003.

## What is not done

No Pi measurement; it would need its own registration and a lean
inference path for arm A. No other form of `A(u)`: no dependence on the
state, no character-dependent synaptic constant, no off-diagonal terms.
No size above 512 unless authorized after this result.

# Part B — Is the 1024-neuron model under-trained?

## Question

In `docs/20`, two of three N = 1024 runs were still improving at epoch
10. Does a longer schedule change the score?

## Run

Arm E, N = 1024, seed 0, **20 epochs**, everything else as `docs/19`.
The registered schedule stretches with the epoch count: learning rate
0.01 for epochs 1–10, 0.0025 for 11–15, 0.000625 for 16–20. One run.

## Registered statistics

1. Validation and test BPC, spike rate, last-epoch gain.
2. **Under-trained iff** the 20-epoch test BPC is lower than the
   10-epoch seed-0 value (1.9695) by more than 0.011, which is the
   larger of 0.01 and the 10-epoch seed range at this size.
3. Descriptive, one seed: its ledger energy and equal-quality ratio
   against the GRU means, beside seed 0's at 10 epochs.

This changes no registered sweep result. `docs/20` stands as the
result of the registered recipe.

## Predictions

- Test BPC 1.930–1.955: under-trained by the rule.
- The equal-quality ratio for this seed falls below 0.50.
- The last-epoch gain is below 0.003.

# Cost

Part A: about 3 hours (G0 about 10 minutes, arm A about 12 minutes per
run at 256 and 40 at 512). Part B: about 4.5 hours. The two run side by
side, 12 threads each, on the M5 Max.
