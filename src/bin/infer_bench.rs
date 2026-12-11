//! Single-threaded inference benchmark for the measured-energy run.
//! Protocol: docs/07-rung3-energy-preregistration.md.
//!
//! usage: infer_bench <snn|snn-res|snn-shared-tau|snn-res-tau|snn-e|gru64|gru32> <weights> <hidden, g_in, or neurons for snn-e> <text8 path> <passes>
//!
//! Each pass steps the model from a zero state through characters
//! [9,400,000, 10,000,000) and scores the test split [9,500,000, 10,000,000).
//! Prints characters stepped, seconds in the stepping loop, and test BPC.

use koopman_snn_lm::corpus::{load_subset, SUBSET, VALID_END, V};
use koopman_snn_lm::encoding::Encoding;
use koopman_snn_lm::gru::{Gru32, Gru64};
use koopman_snn_lm::kdmd_snn::SpikeVec;
use koopman_snn_lm::snn::{softmax_bits64, Model, ModelCfg, Opts, Spectrum};
use std::time::Instant;

const START: usize = 9_400_000;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (kind, wpath) = (a[1].as_str(), a[2].as_str());
    let chars = load_subset(std::path::Path::new(&a[4])).expect("corpus");
    let passes: usize = a[5].parse().unwrap();
    let (mut bits, mut scored, mut stepped, mut spikes) = (0.0f64, 0u64, 0u64, 0u64);
    let mut l = [0.0f64; V];
    let t0;
    match kind {
        "snn" | "snn-res" | "snn-shared-tau" | "snn-res-tau" | "snn-e" => {
            // Arm E (docs/19): the third argument is the neuron count.
            let e = kind == "snn-e";
            let cfg = ModelCfg {
                n: if e { a[3].parse().unwrap() } else { 512 },
                enc: Encoding::OneHot,
                rho0: 0.5,
                g_in: if e { 1.0 } else { a[3].parse().unwrap() },
                k: 0,
                seed: 0,
            };
            let (spec, tau) = match kind {
                "snn" => (Spectrum::LogSpaced, false),
                "snn-res" => (Spectrum::Resonator, false),
                "snn-res-tau" => (Spectrum::Resonator, true),
                _ => (Spectrum::Shared8, true),
            };
            let opts = if e { Opts { tau_s: 0.25, tau_lo: 0.3, ..Opts::default() } } else { Opts::default() };
            let m = Model::load_opts(cfg, spec, tau, &opts, wpath).expect("weights");
            let mut input = SpikeVec::new(m.d_in);
            t0 = Instant::now();
            for _ in 0..passes {
                let mut net = m.to_network().expect("network");
                for t in START..SUBSET - 1 {
                    input.clear();
                    input.push(chars[t] as u32);
                    let out = net.step(&input).expect("step");
                    m.logits(out.active(), &chars, t, &mut l);
                    spikes += out.active().len() as u64;
                    let b = softmax_bits64(&mut l, chars[t + 1] as usize);
                    if t + 1 >= VALID_END {
                        bits += b;
                        scored += 1;
                    }
                    stepped += 1;
                }
            }
        }
        "gru64" | "gru32" => {
            let h: usize = a[3].parse().unwrap();
            macro_rules! run {
                ($ty:ident) => {{
                    for _ in 0..passes {
                        let mut g = $ty::load(wpath, h).expect("weights");
                        for t in START..SUBSET - 1 {
                            g.step(chars[t], &mut l);
                            let b = softmax_bits64(&mut l, chars[t + 1] as usize);
                            if t + 1 >= VALID_END {
                                bits += b;
                                scored += 1;
                            }
                            stepped += 1;
                        }
                    }
                }};
            }
            t0 = Instant::now();
            if kind == "gru64" { run!(Gru64) } else { run!(Gru32) }
        }
        k => panic!("unknown model kind {k}"),
    }
    let secs = t0.elapsed().as_secs_f64();
    println!(
        "BENCH kind={kind} chars={stepped} seconds={secs:.4} chars_per_s={:.0} test_bpc={:.4} mean_spikes={:.2}",
        stepped as f64 / secs,
        bits / scored as f64,
        spikes as f64 / stepped as f64
    );
}
