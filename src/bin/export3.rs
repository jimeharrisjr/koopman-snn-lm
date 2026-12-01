//! Retrain rung 3's arm `S-onehot-s0` exactly as registered and save its
//! weights, for the measured-energy run (rung 3 did not save models).
//! Training is deterministic at a fixed thread count, so the result must
//! reproduce the recorded validation and test BPC; the binary checks it.
//!
//! usage: export3 <text8 path> <out weights>

use koopman_snn_lm::common::lr_at;
use koopman_snn_lm::corpus::{load_subset, SUBSET, TRAIN_END, VALID_END};
use koopman_snn_lm::encoding::Encoding;
use koopman_snn_lm::snn::{calibrated, eval_crate, Model, ModelCfg, Trainer};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let chars = load_subset(std::path::Path::new(&a[1])).expect("corpus");
    let cfg = ModelCfg { n: 512, enc: Encoding::OneHot, rho0: 0.5, g_in: 1.0, k: 0, seed: 0 };
    let (mut m, _) = calibrated(cfg, &chars[..20_000], 1000, 0.1).expect("build");
    let mut tr = Trainer::new(&m, 64, 64, 12);
    for e in 0..10 {
        let (bpc, rate) = tr.epoch(&mut m, &chars[..TRAIN_END], lr_at(e, 10, 0.01) as f64);
        eprintln!("epoch {} train {:.4} rate {:.4}", e + 1, bpc, rate);
    }
    m.save(&a[2]).expect("save");
    let back = Model::load(m.cfg, &a[2]).expect("load");
    let sc = eval_crate(&back, &chars, 0, &[TRAIN_END..VALID_END, VALID_END..SUBSET]).expect("eval");
    println!("g_in {} valid {} test {}", m.cfg.g_in, sc[0].bpc, sc[1].bpc);
    println!(
        "recorded in results/rung3-arms.tsv: g_in 4.181167... valid 2.3827 test 2.3396 => {}",
        if (sc[0].bpc - 2.3827).abs() < 5e-5 && (sc[1].bpc - 2.3396).abs() < 5e-5 { "REPRODUCED" } else { "MISMATCH" }
    );
}
