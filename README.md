# koopman-snn-lm

Can a spiking language model built on the Koopman/DMD linear-plus-control
formulation run with much less compute and power than a conventional one?

This repository holds that investigation. It depends on the
[`kdmd-snn`](https://github.com/jimeharrisjr/koopman-based-SNN) crate for
neuron dynamics, identification and training.

## Status

| Rung | Status | Result |
|---|---|---|
| 1 — linear ceiling | Done 2026-11-24 ([protocol](docs/01-rung1-preregistration.md), [results](docs/02-rung1-results.md)) | 3.077 test BPC on the frozen text8 subset |
| 2 — reservoir | Done 2026-11-24 ([protocol](docs/03-rung2-preregistration.md), [results](docs/04-rung2-results.md)) | Untrained spikes lift above the ceiling: 3.019 test BPC from spikes alone, 2.743 with an 8-character window (3-seed means, N=1024) |
| 3 — registered character probe | Done 2026-11-25 ([protocol](docs/05-rung3-preregistration.md), [results](docs/06-rung3-results.md)) | Kill criterion passed: trained SNN 2.342 test BPC against the 3.077 ceiling. No quality-per-operation advantage yet: a 64-unit GRU reaches 2.236 at lower registered cost |
| 3 — measured energy | Done 2026-12-01 ([protocol](docs/07-rung3-energy-preregistration.md), [results](docs/08-rung3-energy-results.md)) | On a Raspberry Pi 5 the SNN costs 78.7 µJ per character net against 30.5 for the 64-unit GRU: 2.6 times, agreeing with the ledger's direction |
| 4 — spectrum arms | Done 2026-12-03 ([protocol](docs/09-rung4-preregistration.md), [results](docs/10-rung4-results.md)) | The operator changes quality. Resonator blocks reach 2.207 test BPC (log-spaced 2.342, shared time constant 2.416, Legendre 2.600) and are selected for rungs 5–6. Better than the 64-unit GRU's 2.236 but at 1.6 times its registered cost, so still about 0.05 BPC behind the GRU frontier. Descriptive: training the time constants reaches 2.052 on one seed |
| 4 — measured energy | Done 2026-12-03 ([protocol](docs/11-rung4-energy-preregistration.md), [results](docs/13-rung4-energy-results.md)) | On the Pi the resonator costs 117.5 µJ per character: 4.0 times the 64-unit GRU and more than the 128-unit GRU, which is 0.18 BPC better. Behind the measured frontier. Descriptive: the one-seed trained-time-constant model costs 85.2 µJ and sits on the frontier |
| 4 — trained time constants | Done 2026-12-03 ([protocol](docs/12-rung4-trained-tau-preregistration.md), [results](docs/14-rung4-trained-tau-results.md)) | Training the operator's time constants beats every fixed operator: trained resonator 2.041 test BPC, trained LIF 2.046 (3-seed means; fixed resonator 2.207). The trained resonator is selected for rungs 5–6, by a margin inside seed noise. All trained arms are ahead of the GRU frontier on the operation ledger; on the Pi the one trained model measured is on it |
| 4 — measured energy, trained arms | Done 2026-12-03 ([protocol](docs/15-rung4-trained-energy-preregistration.md), [results](docs/17-rung4-trained-energy-results.md)) | Trained LIF over three seeds: 84.6 µJ per character at 2.045 BPC, level with the measured GRU frontier (0.0105 BPC below it). Trained resonator: 104.4 µJ, behind. The trained LIF arm is carried to rungs 5–6 by the owner's decision |
| 4 — controls | Done 2026-12-04 ([protocol](docs/16-rung4-controls-preregistration.md), [results](docs/18-rung4-controls-results.md)) | A fixed all-fast LIF layer reaches 2.083 test BPC, most of the trained gain. One trained spectrum held fixed matches trained LIF (2.042 against 2.046). A resonator without rotation is 0.051 worse than with it and 0.084 better than log-spaced, so the resonator's gain was part rotation, part speed. A faster synapse (τ_s = 0.25) gives 2.032, better than trained LIF by 0.013; flagged to the owner, nothing re-selected |
| Size sweep | Done 2026-12-10 ([protocol](docs/19-size-sweep-preregistration.md), [results](docs/20-size-sweep-results.md)) | Arm E at 128, 256, 512 and 1024 neurons reaches 2.362, 2.170, 2.032 and 1.968 test BPC. At equal BPC it costs 0.65, 0.49, 0.44 and 0.51 of a GRU's ledger energy. The frozen win margin (at most half, beyond seed bands) is met only at 512, so it is not met at three quality levels. The ratio does not improve with size |
| Size sweep — measured energy | Done 2026-12-11 ([protocol](docs/21-size-sweep-energy-preregistration.md), [results](docs/22-size-sweep-energy-results.md)) | On the Pi the SNN costs 0.66, 0.77, 0.91 and 1.10 times an equal-quality GRU at 128, 256, 512 and 1024 neurons. The half-cost margin is met at no size. The SNN's measured energy per ledger operation matches the GRU's at 128 neurons and is twice it at 1024 |
| Lean f32 inference — measured energy | Done 2026-12-11 ([protocol](docs/23-f32-energy-preregistration.md), [results](docs/24-f32-energy-results.md)) | Vectorizable single-precision paths make both models 2 to 3 times cheaper on the Pi. The SNN then costs 0.63, 0.69, 0.89 and 1.28 times an equal-quality GRU at 128, 256, 512 and 1024 neurons. The half-cost margin is met at no size, and the SNN's cost per ledger operation still grows with size |
| 5 | Done 2026-12-11, **did not pass** ([protocol](docs/25-rung5-preregistration.md), [results](docs/26-rung5-results.md)) | A membrane time constant per character is worse than arm E at 256 neurons (2.188 against 2.170 test BPC) and not different at 512 (2.026 against 2.032, inside the seed band). Falsified as registered; the operator stays arm E |
| 1024-neuron schedule check | Done 2026-12-11 (same documents) | Arm E at 1024 neurons, seed 0, trained 20 epochs reaches 1.945 test BPC against 1.970 at 10 epochs: the sweep's recipe under-trained it. Its ledger ratio is 0.41 against 0.52. One seed |
| Size sweep at 20 epochs | Done 2026-12-12 ([protocol](docs/27-size-sweep-20-epochs-preregistration.md), [results](docs/28-size-sweep-20-epochs-results.md)) | Every size was under-trained at 10 epochs: 20 epochs give 2.334, 2.134, 1.997 and 1.942 test BPC at 128, 256, 512 and 1024 neurons, at unchanged ledger cost. Against the 10-epoch GRU curve the ratio is 0.56, 0.40, 0.33 and 0.40. It still does not improve with size. No claim on the win margin: the GRUs were not retrained |
| GRU baselines at 20 epochs | Done 2026-12-12 ([protocol](docs/29-gru-20-epochs-preregistration.md), [results](docs/30-gru-20-epochs-results.md)) | The GRUs were under-trained too (gains of 0.013 to 0.025 BPC). With both models at 20 epochs the SNN costs 0.63, 0.46, 0.41 and 0.48 of an equal-quality GRU's ledger energy at 128, 256, 512 and 1024 neurons. The half-cost margin beyond seed bands holds at two sizes (256, 512), so it is not met at three quality levels |
| 6 | Done 2026-12-13, **did not pass** ([protocol](docs/31-rung6-preregistration.md), [results](docs/32-rung6-results.md)) | The trained recurrent layer cannot be replaced by a low-rank one: DMDc compression at half rank loses 0.04 to 0.09 BPC and costs seven times the operations; no rank lowers the equal-quality cost ratio. DMDc beats plain SVD at every rank, by about a factor of two in rank. Raising the threshold lowers the spike rate little, and fine-tuning restores it |
| 40-epoch check | Done 2026-12-13 (same documents) | Both models are still under-trained at 20 epochs: at 40 the SNN (512 neurons, seed 0) gains 0.026 test BPC to 1.974 and GRU-128 (seed 0) gains 0.016 to 1.982. One seed each |
| 7 onward | Not authorized | |

## Goal

- **Goal:** beat a matched GRU on quality per operation — bits per character
  against energy-weighted operations per character.
- **Stretch goal:** match SpikeGPT's enwik8 result (1.262 bits per character
  at 46M parameters) at a smaller size.

The full set of frozen decisions, the experiment ladder, and what is still
to be fixed before a registered run are in
[docs/00-frozen-decisions.md](docs/00-frozen-decisions.md).

## Discipline

Inherited from `kdmd-snn`: a protocol is committed before the run it governs,
kill criteria are frozen in advance, and negative results are kept. Frozen
decisions are not tuned after results arrive.

## Building

Builds standalone: `kdmd-snn` is fetched from GitHub at the revision pinned
in `Cargo.toml`. Rust 1.85+.

```sh
cargo check
```
