//! Rung 4 addendum — trained time constants as registered arms.
//! Protocol: docs/12-rung4-trained-tau-preregistration.md.
//!
//! usage: rung4b <text8 path> <a|b|report>
//!   a       gate G0 (D-tau seed 0 again), then D-tau and L-tau seeds 1, 2
//!   b       R-tau seeds 0–2
//!   report  Markdown summary on stdout once every run is in the table
//! One line per finished run is appended to results/rung4b-arms.tsv (runs
//! already there are skipped). Trained weights go to models/rung4/.

use koopman_snn_lm::common::lr_at;
use koopman_snn_lm::corpus::{load_subset, SUBSET, TRAIN_END, VALID_END, V};
use koopman_snn_lm::encoding::Encoding;
use koopman_snn_lm::snn::{
    calibrated_spec, eval_crate, mirror_matches_crate, Model, ModelCfg, Spectrum, Trainer,
    RES_TAU_LO, TAU_TRAIN_HI, TAU_TRAIN_LO,
};
use std::io::Write;
use std::time::Instant;

const N: usize = 512;
const EPOCHS: usize = 10;
const LR0: f32 = 0.01;
const TSV: &str = "results/rung4b-arms.tsv";
const RUNG4_TSV: &str = "results/rung4-arms.tsv";
/// Rung 4's recorded D-tau seed-0 values, for gate G0.
const G0_VALID: f64 = 2.0718140827773843;
const G0_TEST: f64 = 2.0518592082477993;
/// The reference: rung 4's fixed resonator.
const R_SEED_RANGE_FLOOR: f64 = 0.0047;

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

/// Both tables share their first eight columns.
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

fn run_arm(name: &str, spec: Spectrum, seed: u64, chars: &[u8]) -> Res {
    if let Some(r) = load(TSV).into_iter().find(|r| r.name == name) {
        eprintln!("[{name}] already done, skipping");
        return r;
    }
    let t0 = Instant::now();
    let cfg = ModelCfg { n: N, enc: Encoding::OneHot, rho0: 0.5, g_in: 1.0, k: 0, seed };
    let (mut m, rate0) = calibrated_spec(cfg, spec, true, &chars[..20_000], 1000, 0.1).expect("build");
    let g1 = eval_crate(&m, chars, 0, &[1..50_000]).expect("eval")[0].bpc;
    assert!((g1 - (V as f64).log2()).abs() < 1e-9, "GATE G1 FAILED for {name}: {g1}");
    let trained = m.n_params() + m.taus_m.len() + m.omega.len();
    eprintln!(
        "[{name}] {spec:?} trained operator, params {trained} g_in {:.4} initial rate {:.4}; G1 {:.4} PASS",
        m.cfg.g_in, rate0, g1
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
    fresh: f64,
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
        fresh: (t[1] + t[2]) / 2.0,
    }
}

/// Registered and spike-driven ledger energy, nJ per character.
fn ledger(rate: f64) -> (f64, f64) {
    let n = N as f64;
    let sbar = rate * n;
    let adds = (1.0 + sbar) * n;
    ((4.5 * 32.0 * n + 0.9 * adds) / 1000.0, (4.5 * 5.0 * n + 0.9 * (adds + 27.0 * sbar)) / 1000.0)
}

/// GRU frontier at registered cost `c` nJ: linear in log cost between
/// GRU-64 (64.1, 2.236) and GRU-128 (238.8, 2.018).
fn frontier(c: f64) -> f64 {
    2.236 + (2.018 - 2.236) * (c / 64.1).ln() / (238.8f64 / 64.1).ln()
}

fn report() {
    let (old, new) = (load(RUNG4_TSV), load(TSV));
    let get = |name: &str| new.iter().chain(old.iter()).find(|r| r.name == name).cloned();
    let mut need = vec!["Dtau-check-s0".to_string()];
    for a in ["Dtau", "Ltau", "Rtau", "R"] {
        for s in 0..3 {
            need.push(format!("{a}-s{s}"));
        }
    }
    let missing: Vec<&String> = need.iter().filter(|n| get(n).is_none()).collect();
    if !missing.is_empty() {
        eprintln!("not finished: {missing:?}");
        std::process::exit(2);
    }
    let chk = get("Dtau-check-s0").unwrap();
    println!("# Rung 4 addendum — trained time constants\n\n## Gates\n");
    println!(
        "G0 regression (D-tau seed 0 through the extended code): valid {:.5} (rung 4: {:.5}), test {:.5} (rung 4: {:.5})  {}",
        chk.valid, G0_VALID, chk.test, G0_TEST,
        if (chk.valid - G0_VALID).abs() < 5e-5 && (chk.test - G0_TEST).abs() < 5e-5 { "PASS" } else { "FAIL" }
    );
    println!("G1, G2: PASS for every run (the run aborts otherwise). G4: `cargo test` before training.\n");

    let arms = [("R (fixed, rung 4)", "R"), ("D-tau", "Dtau"), ("L-tau", "Ltau"), ("R-tau", "Rtau")];
    println!("## Per-seed results\n\n| run | g_in | valid | test | test SE | spike rate | epoch 9→10 gain |\n|---|---|---|---|---|---|---|");
    let mut bands = Vec::new();
    for (label, a) in arms {
        let rs: Vec<Res> = (0..3).map(|s| get(&format!("{a}-s{s}")).unwrap()).collect();
        for r in &rs {
            println!(
                "| {} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4}{} |",
                r.name, r.g_in, r.valid, r.test, r.se, r.rate, r.last_gain,
                if r.last_gain >= 0.003 { " (not converged)" } else { "" }
            );
        }
        bands.push((label, a, band(&rs)));
    }
    let rb = &bands[0].2;
    println!("\n## Registered outcome\n\n| arm | mean valid | mean test | seed range | fresh-seed (1, 2) mean test | spike rate | difference from R | verdict |\n|---|---|---|---|---|---|---|---|");
    println!("| R (fixed) | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} | — | reference |", rb.valid, rb.test, rb.range, rb.fresh, rb.rate);
    let mut best: Option<(&str, f64, bool)> = None;
    for (label, _, b) in &bands[1..] {
        let diff = b.test - rb.test;
        let differs = diff.abs() > 0.01 && diff.abs() > b.range.max(R_SEED_RANGE_FLOOR);
        let verdict = if !differs { "no measurable difference" } else if diff < 0.0 { "better than R" } else { "worse than R" };
        println!(
            "| {label} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} | {:+.4} | {verdict} |",
            b.valid, b.test, b.range, b.fresh, b.rate, diff
        );
        if best.map(|(_, v, _)| b.valid < v).unwrap_or(true) {
            best = Some((label, b.valid, differs && diff < 0.0));
        }
    }
    let (bl, bv, wins) = best.unwrap();
    println!(
        "\nLowest 3-seed mean validation among the trained arms: {bl} ({bv:.4}; R {:.4}).\n**Selection carried to rungs 5 and 6: {}**\n",
        rb.valid,
        if wins { bl.to_string() } else { "the fixed resonator (arm R) is kept".into() }
    );

    println!("## Trained operator parameters\n\n| run | τ percentiles 5 / 25 / 50 / 75 / 95 | within 1% of lower clamp | within 1% of upper clamp |\n|---|---|---|---|");
    let cfg = ModelCfg { n: N, enc: Encoding::OneHot, rho0: 0.5, g_in: 1.0, k: 0, seed: 0 };
    let mut periods = Vec::new();
    for (a, spec, lo) in [("Dtau", Spectrum::Shared8, TAU_TRAIN_LO), ("Ltau", Spectrum::LogSpaced, TAU_TRAIN_LO), ("Rtau", Spectrum::Resonator, RES_TAU_LO)] {
        for s in 0..3 {
            let name = format!("{a}-s{s}");
            let m = Model::load_spec(cfg, spec, true, &format!("models/rung4/{name}.bin")).expect("model file");
            println!(
                "| {name} | {} | {:.3} | {:.3} |",
                pct(&m.taus_m),
                frac(&m.taus_m, |t| t <= lo * 1.01),
                frac(&m.taus_m, |t| t >= TAU_TRAIN_HI / 1.01)
            );
            if spec == Spectrum::Resonator {
                periods.push((name, m.omega.clone()));
            }
        }
    }
    println!("\n| run | period 2π/ω percentiles 5 / 25 / 50 / 75 / 95 | ω = 0 | ω = π | period beyond 64 or ω = 0 | median abs change in ω |\n|---|---|---|---|---|---|");
    let w0 = Model::with_spectrum(cfg, Spectrum::Resonator, false).unwrap().omega;
    for (name, om) in &periods {
        let per: Vec<f64> = om.iter().map(|w| if *w > 0.0 { 2.0 * std::f64::consts::PI / w } else { f64::INFINITY }).collect();
        let mut dw: Vec<f64> = om.iter().zip(&w0).map(|(a, b)| (a - b).abs()).collect();
        dw.sort_by(|a, b| a.total_cmp(b));
        println!(
            "| {name} | {} | {:.3} | {:.3} | {:.3} | {:.3} |",
            pct(&per),
            frac(om, |w| w == 0.0),
            frac(om, |w| w == std::f64::consts::PI),
            frac(&per, |p| p > 64.0),
            dw[dw.len() / 2]
        );
    }

    println!("\n## Operations ledger (nJ per character)\n\n| model | test BPC | spikes per step | registered | spike-driven readout | GRU frontier at registered cost | position |\n|---|---|---|---|---|---|---|");
    for (label, _, b) in &bands {
        let (reg, drv) = ledger(b.rate);
        let f = frontier(reg);
        let pos = if b.test < f - 0.01 { "ahead" } else if b.test > f + 0.01 { "behind" } else { "on" };
        println!("| {label} | {:.4} | {:.1} | {reg:.1} | {drv:.1} | {f:.3} | {pos} |", b.test, b.rate * N as f64);
    }
    println!("| GRU-64 (rung 3) | 2.236 | — | 64.1 | — | | |");
    println!("| GRU-128 (rung 3) | 2.018 | — | 238.8 | — | | |");
}

fn main() {
    let usage = "usage: rung4b <text8 path> <a|b|report>";
    let path = std::env::args().nth(1).expect(usage);
    let mode = std::env::args().nth(2).expect(usage);
    if mode == "report" {
        return report();
    }
    let chars = load_subset(std::path::Path::new(&path)).expect("corpus");
    std::fs::create_dir_all("results").unwrap();
    match mode.as_str() {
        "a" => {
            let chk = run_arm("Dtau-check-s0", Spectrum::Shared8, 0, &chars);
            assert!(
                (chk.valid - G0_VALID).abs() < 5e-5 && (chk.test - G0_TEST).abs() < 5e-5,
                "GATE G0 FAILED: valid {} test {}", chk.valid, chk.test
            );
            eprintln!("G0 PASS: valid {:.5} test {:.5}", chk.valid, chk.test);
            for seed in 1..3 {
                run_arm(&format!("Dtau-s{seed}"), Spectrum::Shared8, seed, &chars);
                run_arm(&format!("Ltau-s{seed}"), Spectrum::LogSpaced, seed, &chars);
            }
        }
        "b" => {
            for seed in 0..3 {
                run_arm(&format!("Rtau-s{seed}"), Spectrum::Resonator, seed, &chars);
            }
        }
        m => panic!("unknown mode {m}"),
    }
}
