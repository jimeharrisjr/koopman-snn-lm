//! Rung 4 controls — fixed fast, transplant, no rotation, lower clamp.
//! Protocol: docs/16-rung4-controls-preregistration.md.
//!
//! usage: rung4c <text8 path> <taus|a|b|report>
//!   taus    write D-tau seed 0's trained time constants to TAUS (from the saved model)
//!   a       gate G0 (D-tau seed 2 again), then arms F and T, seeds 0–2
//!   b       arms Z and E, seeds 0–2
//!   report  Markdown summary on stdout once every run is in the table
//! One line per finished run is appended to results/rung4c-arms.tsv.

use koopman_snn_lm::common::lr_at;
use koopman_snn_lm::corpus::{load_subset, SUBSET, TRAIN_END, VALID_END, V};
use koopman_snn_lm::encoding::Encoding;
use koopman_snn_lm::snn::{
    calibrated_opts, eval_crate, mirror_matches_crate, Model, ModelCfg, Opts, Spectrum, Trainer,
    TAU_TRAIN_HI,
};
use std::io::Write;
use std::time::Instant;

const N: usize = 512;
const EPOCHS: usize = 10;
const LR0: f32 = 0.01;
const TSV: &str = "results/rung4c-arms.tsv";
const TAUS: &str = "results/rung4b-dtau-s0-taus.txt";
/// D-tau seed 2 as recorded in results/rung4b-arms.tsv, for gate G0.
const G0_VALID: f64 = 2.066197862745695;
const G0_TEST: f64 = 2.041318662489609;
/// References: (3-seed mean test, seed range).
const DTAU: (f64, f64) = (2.0458, 0.0105);
const R: (f64, f64) = (2.2070, 0.0047);
const L: (f64, f64) = (2.3425, 0.0188);

#[derive(Clone, Debug)]
struct Res {
    name: String,
    g_in: f64,
    valid: f64,
    test: f64,
    se: f64,
    rate: f64,
    last_gain: f64,
}

fn load(path: &str) -> Vec<Res> {
    let Ok(s) = std::fs::read_to_string(path) else { return Vec::new() };
    s.lines()
        .filter(|l| !l.starts_with('#') && !l.is_empty())
        .map(|l| {
            let f: Vec<&str> = l.split('\t').collect();
            Res {
                name: f[0].into(),
                g_in: f[2].parse().unwrap(),
                valid: f[3].parse().unwrap(),
                test: f[4].parse().unwrap(),
                se: f[5].parse().unwrap(),
                rate: f[6].parse().unwrap(),
                last_gain: f[7].parse().unwrap(),
            }
        })
        .collect()
}

fn cfg0() -> ModelCfg {
    ModelCfg { n: N, enc: Encoding::OneHot, rho0: 0.5, g_in: 1.0, k: 0, seed: 0 }
}

fn read_taus() -> Vec<f64> {
    let t: Vec<f64> = std::fs::read_to_string(TAUS).expect("taus file; run `rung4c <path> taus`")
        .lines().filter(|l| !l.is_empty()).map(|l| l.parse().unwrap()).collect();
    assert_eq!(t.len(), N);
    t
}

fn e_opts() -> Opts {
    Opts { tau_s: 0.25, tau_lo: 0.3, ..Opts::default() }
}

fn run_arm(name: &str, spec: Spectrum, train: bool, opts: &Opts, seed: u64, chars: &[u8]) -> Res {
    if let Some(r) = load(TSV).into_iter().find(|r| r.name == name) {
        eprintln!("[{name}] already done, skipping");
        return r;
    }
    let t0 = Instant::now();
    let cfg = ModelCfg { n: N, enc: Encoding::OneHot, rho0: 0.5, g_in: 1.0, k: 0, seed };
    let (mut m, rate0) = calibrated_opts(cfg, spec, train, opts, &chars[..20_000], 1000, 0.1).expect("build");
    let g1 = eval_crate(&m, chars, 0, &[1..50_000]).expect("eval")[0].bpc;
    assert!((g1 - (V as f64).log2()).abs() < 1e-9, "GATE G1 FAILED for {name}: {g1}");
    let trained = m.n_params() + if train { m.taus_m.len() } else { 0 };
    eprintln!(
        "[{name}] {spec:?} train_tau={train} tau_s={} zero_omega={} custom_taus={} params {trained} g_in {:.4} initial rate {:.4}; G1 {:.4} PASS",
        opts.tau_s, opts.zero_omega, opts.taus.is_some(), m.cfg.g_in, rate0, g1
    );
    let mut tr = Trainer::new(&m, 64, 64, 12);
    let mut curve: Vec<f64> = Vec::new();
    for e in 0..EPOCHS {
        let lr = lr_at(e, EPOCHS, LR0) as f64;
        let (bpc, rate) = tr.epoch(&mut m, &chars[..TRAIN_END], lr);
        let v = eval_crate(&m, chars, 8_900_000, &[TRAIN_END..VALID_END]).expect("eval")[0];
        eprintln!(
            "[{name}] epoch {:2} lr {:.5} train {:.4} rate {:.4} | monitor valid {:.4} | {:.0} s",
            e + 1, lr, bpc, rate, v.bpc, t0.elapsed().as_secs_f64()
        );
        curve.push(v.bpc);
    }
    assert!(mirror_matches_crate(&m, &chars[..20_000]).expect("gate"), "GATE G2 FAILED for {name}");
    std::fs::create_dir_all("models/rung4").unwrap();
    m.save(&format!("models/rung4/{name}.bin")).unwrap();
    let sc = eval_crate(&m, chars, 0, &[TRAIN_END..VALID_END, VALID_END..SUBSET]).expect("eval");
    let res = Res {
        name: name.into(),
        g_in: m.cfg.g_in,
        valid: sc[0].bpc,
        test: sc[1].bpc,
        se: sc[1].se,
        rate: sc[1].rate,
        last_gain: curve[EPOCHS - 2] - curve[EPOCHS - 1],
    };
    eprintln!(
        "[{name}] FINAL valid {:.5} test {:.5} (SE {:.4}) rate {:.4} | G2 PASS | {:.0} s",
        res.valid, res.test, res.se, res.rate, t0.elapsed().as_secs_f64()
    );
    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(TSV).unwrap();
    writeln!(
        f,
        "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
        res.name, trained, res.g_in, res.valid, res.test, res.se, res.rate, res.last_gain,
        curve.iter().map(|x| format!("{x:.4}")).collect::<Vec<_>>().join(",")
    )
    .unwrap();
    res
}

fn pct(xs: &[f64]) -> String {
    let mut t = xs.to_vec();
    t.sort_by(|a, b| a.total_cmp(b));
    let q = |p: f64| t[((t.len() - 1) as f64 * p).round() as usize];
    [0.05, 0.25, 0.5, 0.75, 0.95].iter().map(|&p| format!("{:.3}", q(p))).collect::<Vec<_>>().join(" / ")
}

fn frac(xs: &[f64], f: impl Fn(f64) -> bool) -> f64 {
    xs.iter().filter(|&&x| f(x)).count() as f64 / xs.len() as f64
}

struct Band {
    valid: f64,
    test: f64,
    range: f64,
    rate: f64,
}

fn band(rs: &[Res]) -> Band {
    let n = rs.len() as f64;
    let t: Vec<f64> = rs.iter().map(|r| r.test).collect();
    let (mn, mx) = (t.iter().cloned().fold(f64::MAX, f64::min), t.iter().cloned().fold(f64::MIN, f64::max));
    Band {
        valid: rs.iter().map(|r| r.valid).sum::<f64>() / n,
        test: t.iter().sum::<f64>() / n,
        range: mx - mn,
        rate: rs.iter().map(|r| r.rate).sum::<f64>() / n,
    }
}

/// Registered and spike-driven ledger energy, nJ per character.
fn ledger(state_macs: f64, rate: f64) -> (f64, f64) {
    let n = N as f64;
    let sbar = rate * n;
    let adds = (1.0 + sbar) * n;
    ((4.5 * (state_macs + 27.0) * n + 0.9 * adds) / 1000.0, (4.5 * state_macs * n + 0.9 * (adds + 27.0 * sbar)) / 1000.0)
}

fn verdict(b: &Band, reference: (f64, f64), name: &str) -> String {
    let diff = b.test - reference.0;
    let differs = diff.abs() > 0.01 && diff.abs() > b.range.max(reference.1);
    format!(
        "{:+.4} against {name}: {}",
        diff,
        if !differs { "no measurable difference" } else if diff < 0.0 { "better" } else { "worse" }
    )
}

fn report() {
    let done = load(TSV);
    let get = |name: &str| done.iter().find(|r| r.name == name).cloned();
    let mut need = vec!["Dtau-check-s2".to_string()];
    for a in ["F", "T", "Z", "E"] {
        for s in 0..3 {
            need.push(format!("{a}-s{s}"));
        }
    }
    let missing: Vec<&String> = need.iter().filter(|n| get(n).is_none()).collect();
    if !missing.is_empty() {
        eprintln!("not finished: {missing:?}");
        std::process::exit(2);
    }
    let chk = get("Dtau-check-s2").unwrap();
    println!("# Rung 4 controls\n\n## Gates\n");
    println!(
        "G0 regression (D-tau seed 2 through the extended code): valid {:.5} (recorded {:.5}), test {:.5} (recorded {:.5})  {}",
        chk.valid, G0_VALID, chk.test, G0_TEST,
        if (chk.valid - G0_VALID).abs() < 5e-5 && (chk.test - G0_TEST).abs() < 5e-5 { "PASS" } else { "FAIL" }
    );
    println!("G1, G2: PASS for every run (the run aborts otherwise). G5: `cargo test` before training.\n");
    println!("## Per-seed results\n\n| run | g_in | valid | test | test SE | spike rate | epoch 9→10 gain |\n|---|---|---|---|---|---|---|");
    let mut bands = Vec::new();
    for a in ["F", "T", "Z", "E"] {
        let rs: Vec<Res> = (0..3).map(|s| get(&format!("{a}-s{s}")).unwrap()).collect();
        for r in &rs {
            println!(
                "| {} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4}{} |",
                r.name, r.g_in, r.valid, r.test, r.se, r.rate, r.last_gain,
                if r.last_gain >= 0.003 { " (not converged)" } else { "" }
            );
        }
        bands.push((a, band(&rs)));
    }
    println!("\n## Registered comparisons\n\n| arm | mean valid | mean test | seed range | spike rate | comparison |\n|---|---|---|---|---|---|");
    for (a, b) in &bands {
        let cmp = match *a {
            "Z" => format!("{}; {}", verdict(b, R, "R"), verdict(b, L, "L")),
            _ => verdict(b, DTAU, "D-tau"),
        };
        println!("| {a} | {:.4} | {:.4} | {:.4} | {:.4} | {cmp} |", b.valid, b.test, b.range, b.rate);
    }
    println!("| D-tau (reference) | 2.0710 | {:.4} | {:.4} | 0.0883 | |", DTAU.0, DTAU.1);
    println!("| R (reference) | 2.2388 | {:.4} | {:.4} | 0.1290 | |", R.0, R.1);
    println!("| L (reference) | 2.3850 | {:.4} | {:.4} | 0.0886 | |", L.0, L.1);

    println!("\n## Arm E — trained time constants (τ_s = 0.25, clamp 0.3)\n\n| run | τ_m percentiles 5 / 25 / 50 / 75 / 95 | within 1% of lower clamp | within 1% of upper clamp |\n|---|---|---|---|");
    for s in 0..3 {
        let name = format!("E-s{s}");
        let m = Model::load_opts(cfg0(), Spectrum::Shared8, true, &e_opts(), &format!("models/rung4/{name}.bin")).expect("model file");
        println!(
            "| {name} | {} | {:.3} | {:.3} |",
            pct(&m.taus_m),
            frac(&m.taus_m, |t| t <= 0.3 * 1.01),
            frac(&m.taus_m, |t| t >= TAU_TRAIN_HI / 1.01)
        );
    }
    println!("| transplanted spectrum (arm T) | {} | | |", pct(&read_taus()));

    println!("\n## Operations ledger (nJ per character)\n\n| model | test BPC | spikes per step | registered | spike-driven readout |\n|---|---|---|---|---|");
    for (a, b) in &bands {
        let (reg, drv) = ledger(5.0, b.rate);
        println!("| {a} | {:.4} | {:.1} | {reg:.1} | {drv:.1} |", b.test, b.rate * N as f64);
        if *a == "Z" {
            let (reg, drv) = ledger(2.0, b.rate);
            println!("| Z as a one-state neuron | {:.4} | {:.1} | {reg:.1} | {drv:.1} |", b.test, b.rate * N as f64);
        }
    }
    println!("| D-tau | 2.0458 | 45.2 | 95.0 | 33.9 |");
    println!("| GRU-64 (rung 3) | 2.236 | — | 64.1 | — |");
    println!("| GRU-128 (rung 3) | 2.018 | — | 238.8 | — |");
}

fn main() {
    let usage = "usage: rung4c <text8 path> <taus|a|b|report>";
    let path = std::env::args().nth(1).expect(usage);
    let mode = std::env::args().nth(2).expect(usage);
    if mode == "report" {
        return report();
    }
    if mode == "taus" {
        let m = Model::load_spec(cfg0(), Spectrum::Shared8, true, "models/rung4/Dtau-s0.bin").expect("Dtau-s0 model");
        let s: String = m.taus_m.iter().map(|t| format!("{t:?}\n")).collect();
        std::fs::write(TAUS, s).unwrap();
        assert_eq!(read_taus(), m.taus_m);
        return;
    }
    let chars = load_subset(std::path::Path::new(&path)).expect("corpus");
    let d = Opts::default();
    match mode.as_str() {
        "a" => {
            let chk = run_arm("Dtau-check-s2", Spectrum::Shared8, true, &d, 2, &chars);
            assert!(
                (chk.valid - G0_VALID).abs() < 5e-5 && (chk.test - G0_TEST).abs() < 5e-5,
                "GATE G0 FAILED: valid {} test {}", chk.valid, chk.test
            );
            eprintln!("G0 PASS: valid {:.5} test {:.5}", chk.valid, chk.test);
            let f = Opts { taus: Some(vec![0.6; N]), ..Opts::default() };
            let t = Opts { taus: Some(read_taus()), ..Opts::default() };
            for seed in 0..3 {
                run_arm(&format!("F-s{seed}"), Spectrum::Shared8, false, &f, seed, &chars);
                run_arm(&format!("T-s{seed}"), Spectrum::Shared8, false, &t, seed, &chars);
            }
        }
        "b" => {
            let z = Opts { zero_omega: true, ..Opts::default() };
            for seed in 0..3 {
                run_arm(&format!("Z-s{seed}"), Spectrum::Resonator, false, &z, seed, &chars);
                run_arm(&format!("E-s{seed}"), Spectrum::Shared8, true, &e_opts(), seed, &chars);
            }
        }
        m => panic!("unknown mode {m}"),
    }
}
