# 09 — Rung 4 pre-registration: the spectrum arms

**Registered:** 2026-12-02 · **Status:** frozen before any rung-4 code
exists and before any network with a spectrum other than rung 3's has
seen corpus text. Run authorized by the owner on 2026-12-02 ("run it"),
accepting the choices below as written. Governed by `docs/00-frozen-decisions.md`;
corpus, split and metric exactly as `docs/01-rung1-preregistration.md`;
model, training and evaluation exactly as
`docs/05-rung3-preregistration.md` except where this file says otherwise.

## Question

The frozen ladder gives this rung one line: "Default, log-spaced,
resonator and Legendre-operator initialisations." Rung 3 fixed the
neurons' linear dynamics at log-spaced time constants and trained only
the weights. Rung 4 asks: **at a fixed size and training budget, does the
choice of the layer's linear operator `A` change quality?** The operator
is the part of the model the Koopman formulation owns, so this is the
first rung that tests it.

Rung 3 left the SNN at 2.342 test BPC, 0.106 behind a 64-unit GRU that
costs less. A spectrum that closes part of that gap at no extra cost
would be the first movement toward the goal.

## What exists before this registration

- Rung 3's code and results. The log-spaced arm of this rung **is**
  rung 3's selected configuration and is not re-run: 3-seed mean test
  BPC 2.3425 (2.3396, 2.3534, 2.3346; range 0.0188), validation mean
  2.3849.
- No rung-4 code. `src/snn.rs` hard-wires the LIF block `[α γ; 0 β]`; it
  must be generalised before the run (see "Code to be written").
- Checked on 2026-12-02 against the pinned crate (`e8480f5`): all four
  arms can be built from its public API with no crate change —
  `KoopmanLayer::new` with `Operator::PerNeuron` blocks and
  `with_coupling` for the resonator, `Operator::Dense` for the Legendre
  operator, and `lif_entry_grads` for the learned-τ stage.

## Choices made here that the ladder did not fix

The ladder names the four arms and nothing else. Everything in this
list is this file's choice, accepted by the owner with the authorization and
closed from this commit on:

1. The spectrum is **fixed** in the registered arms, as in rung 3;
   "initialisation" is tested separately in a descriptive stage where
   time constants are trained.
2. "Default" means one shared membrane time constant of **8 characters**,
   the geometric mean of the log-spaced arm's 1–64.
3. The resonator and Legendre parameterisations below.
4. **No stop condition.** The ladder says a failure stops the climb, but
   no outcome of a comparison between spectra shows the approach has
   failed. The rung's registered outcome is a **selection**: which
   operator rungs 5 and 6 inherit. Only a failed gate voids the run.

## Common to every arm

N = 512, one recurrent layer, one step per character, one-hot input,
threshold 1, subtractive reset on the thresholded variable, readout
`logits = b + R·s_t`, trained `W_in`, `W_rec` (initially `0.5·G/√N`) and
readout. Truncated BPTT over 64 characters, 64 streams, fast-sigmoid
surrogate, Adam, gradient-norm clip 1.0, lr0 = 0.01 with rung 3's
schedule, 10 epochs, 12 threads on the Apple M5 Max, no early stopping.
`g_in` is recalibrated per arm and seed to an initial spike rate of 0.1
on training characters 1,000–20,000. Seed `s` draws the same Gaussian
matrices as rung 3's seed `s`. 289,819 parameters in every arm.

**No per-arm tuning.** Learning rate, schedule and calibration target
are rung 3's for every arm. An arm that trains badly under them is
reported as it comes out.

## Arms

| arm | operator `A` | state variables |
|---|---|---|
| **D** — default | LIF block, τ_m = 8 for every neuron, τ_s = 0.5 | 2 per neuron |
| **L** — log-spaced | LIF block, τ_m log-spaced 1–64, τ_s = 0.5 (rung 3, reused) | 2 per neuron |
| **R** — resonator | damped rotation per neuron | 2 per neuron |
| **G** — Legendre | 64 Legendre memory blocks of order 8 | 1 per neuron |

**D and L** are built by `KoopmanLayer::lif_hetero`, as rung 3.

**R — resonator.** Neuron `j` has state `(v, u)` and

```
v' = ρ_j (cos ω_j · v − sin ω_j · u) + (1 − ρ_j) · d_j
u' = ρ_j (sin ω_j · v + cos ω_j · u)
```

with spike and subtractive reset on `v`. Its eigenvalues are
`ρ_j e^{±iω_j}`.

- Decay: `ρ_j = exp(−1/τ_j)`, `τ_j` log-spaced 1–64 by neuron index,
  identical to arm L's membrane time constants. R differs from L in
  rotation, not in decay envelope (and in having no synaptic filter).
- Period: `ω_j = 2π/P_j`, with `P` log-spaced over 2–64 characters and
  assigned by the fixed shuffle `P_j = 2·32^{((317·j) mod 512)/511}`, so
  decay and period are spread over the whole grid and not tied together.
- Coupling `(1 − ρ_j, 0)`: unit steady-state gain in the limit of no
  rotation, matching the LIF arms' normalisation.

**G — Legendre operator.** The 512 state variables form 64 groups of
8. Group `g` carries the Legendre Memory Unit system of order 8 and
window `θ_g`, `ẋ = (A_L x + B_L u)/θ_g`, with (Voelker et al. 2019)

```
A_L[i][k] = (2i+1) · (−1 if i < k else (−1)^{i−k+1})
B_L[i]    = (2i+1) · (−1)^i
```

discretised exactly for a one-character step: `Ā_g = exp(A_L/θ_g)`,
`B̄_g = A_L⁻¹(Ā_g − I)B_L`. Windows `θ_g` are log-spaced 8–64 characters
over the 64 groups.

- The layer's operator is the 512×512 block-diagonal matrix of the
  `Ā_g`, passed to the crate as `Operator::Dense` with one state
  variable per neuron. **Every Legendre coefficient is therefore a
  thresholded neuron** with subtractive reset; a spike perturbs the
  memory it belongs to. That is what "dropping the operator into a
  Koopman layer" means with this crate, and it is part of what is tested.
- `W_in` is initialised so each group starts as a true Legendre memory
  of one scalar signal: `W_in[8g+q, c] = g_in · b̂_{g,q} · G[8g, c]`,
  where `b̂_g` is `B̄_g` scaled to unit root-mean-square and `G` is the
  seed's Gaussian matrix. It is then trained freely, like every other
  weight. `W_rec` is initialised as in the other arms.
- Arm G has half the state variables of the others (512 against 1,024)
  at the same neuron and parameter count.

## Stages

**Stage 1 — registered.** Arms D, R and G, seeds 0, 1, 2: nine runs.
Arm L's three results are taken from `results/rung3-arms.tsv`.

**Stage 2 — descriptive: is the spectrum found unaided?** Seed 0 only.

- **D-τ**: arm D with `log τ_m` trained per neuron.
- **L-τ**: arm L with `log τ_m` trained per neuron.

Gradients for the propagator entries come from the crate's
`lif_entry_grads`. `log τ_m` is updated by the same Adam and schedule as
the weights and clamped to τ_m ∈ [0.6, 512]; τ_s stays 0.5. Reported:
BPC, and the 5th, 25th, 50th, 75th and 95th percentiles of the learned
τ_m. If D-τ reaches arm L, initialisation matters little and training
finds the spectrum; if it stays near arm D, the designed spectrum is
doing work training does not.

## Evaluation

As rung 3: trained weights are loaded into `kdmd_snn::Network`, stepped
from a zero state continuously through all 10,000,000 characters;
validation and test BPC, naive standard error, mean test-split spike
rate. Every reported number comes from the crate.

## Gates (a failed gate voids the arm; G0 or G1 failing voids the run)

- **G0 — regression.** The generalised code, run on arm L seed 0,
  reproduces rung 3's validation 2.38271 and test 2.33961 to 5e-5.
- **G1.** The untrained model of each arm with `R = b = 0` scores
  log2(27) = 4.7549 BPC through the evaluation path.
- **G2.** For every trained model, the in-repo training mirror and the
  crate emit identical spikes over training characters 0–20,000.
- **G3 — operators are what they claim.** Unit tests, run before any
  training: each resonator block has eigenvalue modulus `ρ_j` and angle
  `ω_j` to 1e-12; every `Ā_g` has spectral radius below 1 and satisfies
  `Ā_g·Ā_g = exp(2A_L/θ_g)` to 1e-10; and, with thresholds disabled, a
  group driven by a constant input 1 settles to `(1, 0, …, 0)` to 1e-9
  (a constant signal has only its zeroth Legendre coefficient).

## Registered outcome

For arm X ∈ {D, R, G}: **difference** := (3-seed mean test BPC of X) −
2.3425. X **differs from log-spaced** iff |difference| > 0.01 and
|difference| > the larger of X's seed range and 0.0188. Otherwise the
result is "no measurable difference".

**Selection carried to rungs 5 and 6:** the arm with the lowest 3-seed
mean **validation** BPC, if it is better than log-spaced by the rule
above on test. Otherwise log-spaced is kept. Stage 2 selects nothing.

## Operations ledger

Per predicted character, same energy weights and conventions as rung 3
(4.5 pJ per multiply-accumulate, 0.9 pJ per addition, readout charged
dense in the registered count, spike-driven count beside it), with the
measured mean spike count s̄ of each arm:

| arm | multiply-accumulates (state step + readout) | additions |
|---|---|---|
| D, L | 5N + 27N | (1 + s̄)·N |
| R | 5N + 27N | (1 + s̄)·N |
| G | 8N + 27N | (1 + s̄)·N |

Arm G's unit input coupling costs no multiply; its block-diagonal
operator costs 8 per state variable. Reported with each arm: both
ledgers, and rung 3's three GRU points beside them. The crate applies
arm G's operator as a dense 512×512 product; the ledger charges the
block structure, and the write-up will say so.

## Code to be written (after this file is pushed, before the run)

- `src/snn.rs`: a general operator in the model and the training mirror
  (per-neuron 2×2 blocks with couplings; block-diagonal groups), forward
  and backward; `log τ_m` gradients for stage 2; a small matrix
  exponential for the Legendre blocks.
- `src/bin/rung4.rs`: the arms, with arm-level resume through
  `results/rung4-arms.tsv` as rung 3.
- The mirror must sum each Legendre block in ascending column order so
  that it matches the crate's dense product bit for bit (gate G2).
- A pilot on rung 3's **synthetic** order-2 Markov source is permitted,
  to check that the code runs, the gates pass and the run fits its time
  budget. It reads no corpus text and fixes no hyperparameter.

Expected run time: about 25 minutes per LIF or resonator run and about
an hour per Legendre run (its evaluation through the crate's dense
operator is slow), so about seven hours in all.

## Predictions (stated before running; misses will be recorded)

- **D is worse than log-spaced**, differing by the rule, by 0.02–0.15
  BPC.
- **R shows no measurable difference** from log-spaced (within 0.03
  either way).
- **G is worse than log-spaced** by more than 0.03: resetting every
  coefficient damages the memory, and it has half the state.
- **No arm beats log-spaced; log-spaced is carried forward.**
- D-τ recovers at least half of the gap between D and L, and its learned
  τ_m spreads to cover at least a factor of 8 between its 5th and 95th
  percentiles. L-τ moves less than 0.02 from L.
- Seed range below 0.03 in every arm; final test-split spike rate
  between 0.03 and 0.2 in every arm.
- No arm reaches GRU-64's 2.236.

## Not in this rung

No change of size, depth, encoding, readout, learning rate or training
length; no additive window; no trained resonator or Legendre parameters;
no mixed populations (part LIF, part resonator); no wider log-spaced
range; no token-dependent decay (rung 5); no DMDc compression (rung 6);
no new GRU runs; no measured energy on the Raspberry Pi. If an arm other
than log-spaced is selected, its measured energy is owed before any
cost claim is made for it.
