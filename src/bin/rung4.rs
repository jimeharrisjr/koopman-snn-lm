//! Rung 4 — the spectrum arms.
//! Protocol: docs/09-rung4-preregistration.md (frozen before this file existed).
//!
//! usage: rung4 <text8 path> <pair|leg|report>
//!   pair    gate G0, then arms D and R (seeds 0–2) and stage 2 (D-tau, L-tau)
//!   leg     arm G (seeds 0–2)
//!   report  Markdown summary on stdout once every arm is in the table
//! One line per finished arm is appended to results/rung4-arms.tsv (arms
//! already there are skipped). Trained weights go to models/rung4/.

use koopman_snn_lm::common::lr_at;
use koopman_snn_lm::corpus::{load_subset, SUBSET, TRAIN_END, VALID_END, V};
use koopman_snn_lm::encoding::Encoding;
use koopman_snn_lm::snn::{
    calibrated_spec, eval_crate, mirror_matches_crate, Model, ModelCfg, Spectrum, Trainer,
};
use std::io::Write;
use std::time::Instant;

const N: usize = 512;
const EPOCHS: usize = 10;
const LR0: f32 = 0.01;
const STREAMS: usize = 64;
const T_LEN: usize = 64;
const THREADS: usize = 12;
const TSV: &str = "results/rung4-arms.tsv";
const RUNG3_TSV: &str = "results/rung3-arms.tsv";
/// Rung 3's recorded seed-0 values, for gate G0.
const G0_VALID: f64 = 2.38271;
const G0_TEST: f64 = 2.33961;

#[derive(Clone, Debug)]
struct Res {
    name: String,
    params: usize,
    g_in: f64,
    valid: f64,
    test: f64,
    se: f64,
    rate: f64,
    last_gain: f64,
    curve: String,
    taus: String,
}

fn parse(l: &str) -> Res {
    let f: Vec<&str> = l.split('\t').collect();
    Res {
        name: f[0].into(),
        params: f[1].parse().unwrap(),
        g_in: f[2].parse().unwrap(),
        valid: f[3].parse().unwrap(),
        test: f[4].parse().unwrap(),
        se: f[5].parse().unwrap(),
        rate: f[6].parse().unwrap(),
        last_gain: f[7].parse().unwrap(),
        curve: f[8].into(),
        taus: f[9].into(),
    }
}

fn load_done() -> Vec<Res> {
    let Ok(s) = std::fs::read_to_string(TSV) else { return Vec::new() };
    s.lines().filter(|l| !l.starts_with('#') && !l.is_empty()).map(parse).collect()
}

/// Rung 3's log-spaced results (arm L), from its own table.
fn load_rung3() -> Vec<Res> {
    let s = std::fs::read_to_string(RUNG3_TSV).expect("rung 3 table");
    let mut out = Vec::new();
    for seed in 0..3 {
        let name = format!("S-onehot-s{seed}");
        let l = s.lines().find(|l| l.split('\t').next() == Some(name.as_str())).expect("rung 3 arm");
        let f: Vec<&str> = l.split('\t').collect();
        out.push(Res {
            name: format!("L-s{seed} (rung 3)"),
            params: f[1].parse().unwrap(),
            g_in: f[2].parse().unwrap(),
            valid: f[3].parse().unwrap(),
            test: f[4].parse().unwrap(),
            se: f[5].parse().unwrap(),
            rate: f[6].parse().unwrap(),
            last_gain: f[8].parse().unwrap(),
            curve: f[9].into(),
            taus: "-".into(),
        });
    }
    out
}

fn run_arm(name: &str, spec: Spectrum, train_tau: bool, seed: u64, chars: &[u8]) -> Res {
    if let Some(r) = load_done().into_iter().find(|r| r.name == name) {
        eprintln!("[{name}] already done, skipping");
        return r;
    }
    let t0 = Instant::now();
    let cfg = ModelCfg { n: N, enc: Encoding::OneHot, rho0: 0.5, g_in: 1.0, k: 0, seed };
    // Gate G1: the untrained model with a zero readout scores log2(27).
    let (mut m, rate0) = calibrated_spec(cfg, spec, train_tau, &chars[..20_000], 1000, 0.1).expect("build");
    let g1 = eval_crate(&m, chars, 0, &[1..50_000]).expect("eval")[0].bpc;
    assert!((g1 - (V as f64).log2()).abs() < 1e-9, "GATE G1 FAILED for {name}: {g1}");
    eprintln!(
        "[{name}] {spec:?} train_tau={train_tau} params {} g_in {:.4} initial rate {:.4}; G1 {:.4} PASS",
        m.n_params(), m.cfg.g_in, rate0, g1
    );
    let mut tr = Trainer::new(&m, STREAMS, T_LEN, THREADS);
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
    assert!(
        mirror_matches_crate(&m, &chars[..20_000]).expect("gate"),
        "GATE G2 FAILED for {name}"
    );
    std::fs::create_dir_all("models/rung4").unwrap();
    m.save(&format!("models/rung4/{name}.bin")).unwrap();
    let sc = eval_crate(&m, chars, 0, &[TRAIN_END..VALID_END, VALID_END..SUBSET]).expect("eval");
    let taus = if train_tau {
        let mut t = m.taus_m.clone();
        t.sort_by(|a, b| a.total_cmp(b));
        let q = |p: f64| t[((t.len() - 1) as f64 * p).round() as usize];
        format!("{:.3},{:.3},{:.3},{:.3},{:.3}", q(0.05), q(0.25), q(0.5), q(0.75), q(0.95))
    } else {
        "-".into()
    };
    let res = Res {
        name: name.into(),
        params: m.n_params(),
        g_in: m.cfg.g_in,
        valid: sc[0].bpc,
        test: sc[1].bpc,
        se: sc[1].se,
        rate: sc[1].rate,
        last_gain: curve[EPOCHS - 2] - curve[EPOCHS - 1],
        curve: curve.iter().map(|x| format!("{x:.4}")).collect::<Vec<_>>().join(","),
        taus,
    };
    eprintln!(
        "[{name}] FINAL valid {:.5} test {:.5} (SE {:.4}) rate {:.4} | G2 PASS | {:.0} s",
        res.valid, res.test, res.se, res.rate, t0.elapsed().as_secs_f64()
    );
    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(TSV).unwrap();
    writeln!(
        f,
        "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
        res.name, res.params, res.g_in, res.valid, res.test, res.se, res.rate, res.last_gain,
        res.curve, res.taus
    )
    .unwrap();
    res
}

fn row(r: &Res) -> String {
    format!(
        "| {} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} | {} |",
        r.name,
        r.g_in,
        r.valid,
        r.test,
        r.se,
        r.rate,
        if r.last_gain >= 0.003 { format!("NOT CONVERGED ({:.4})", r.last_gain) } else { format!("{:.4}", r.last_gain) }
    )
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
fn ledger(state_macs_per_n: f64, rate: f64) -> (f64, f64) {
    let n = N as f64;
    let sbar = rate * n;
    let adds = (1.0 + sbar) * n;
    let reg = 4.5 * (state_macs_per_n * n + 27.0 * n) + 0.9 * adds;
    let drv = 4.5 * (state_macs_per_n * n) + 0.9 * (adds + 27.0 * sbar);
    (reg / 1000.0, drv / 1000.0)
}

fn report() {
    let done = load_done();
    let get = |name: &str| done.iter().find(|r| r.name == name).cloned();
    let mut missing = Vec::new();
    let mut need = vec!["L-check-s0".to_string(), "Dtau-s0".into(), "Ltau-s0".into()];
    for a in ["D", "R", "G"] {
        for s in 0..3 {
            need.push(format!("{a}-s{s}"));
        }
    }
    for n in &need {
        if get(n).is_none() {
            missing.push(n.clone());
        }
    }
    if !missing.is_empty() {
        eprintln!("not finished: {missing:?}");
        std::process::exit(2);
    }
    let l = load_rung3();
    let lb = band(&l);
    let chk = get("L-check-s0").unwrap();
    println!("# Rung 4 — the spectrum arms\n\n## Gates\n");
    println!(
        "G0 regression (arm L seed 0 through the generalised code): valid {:.5} (rung 3: {:.5}), test {:.5} (rung 3: {:.5})  {}",
        chk.valid, G0_VALID, chk.test, G0_TEST,
        if (chk.valid - G0_VALID).abs() < 5e-5 && (chk.test - G0_TEST).abs() < 5e-5 { "PASS" } else { "FAIL" }
    );
    println!("G1 untrained, zero readout = log2 27: PASS for every arm (the run aborts otherwise)");
    println!("G2 mirror == crate spikes: PASS for every trained model (the run aborts otherwise)");
    println!("G3 operator unit tests: run by `cargo test` before training\n");

    let head = "| arm | g_in | valid | test | test SE | test spike rate | epoch 9→10 gain |\n|---|---|---|---|---|---|---|";
    println!("## Stage 1 — registered arms\n\n{head}");
    l.iter().for_each(|r| println!("{}", row(r)));
    let mut bands = Vec::new();
    for a in ["D", "R", "G"] {
        let rs: Vec<Res> = (0..3).map(|s| get(&format!("{a}-s{s}")).unwrap()).collect();
        rs.iter().for_each(|r| println!("{}", row(r)));
        bands.push((a, band(&rs)));
    }
    println!("\n| arm | 3-seed mean valid | 3-seed mean test | seed range | mean spike rate | difference from L | verdict |\n|---|---|---|---|---|---|---|");
    println!("| L (rung 3) | {:.4} | {:.4} | {:.4} | {:.4} | — | reference |", lb.valid, lb.test, lb.range, lb.rate);
    let mut best: Option<(&str, f64)> = None;
    for (a, b) in &bands {
        let diff = b.test - lb.test;
        let differs = diff.abs() > 0.01 && diff.abs() > b.range.max(lb.range);
        let verdict = if !differs {
            "no measurable difference"
        } else if diff < 0.0 {
            "better than log-spaced"
        } else {
            "worse than log-spaced"
        };
        println!("| {a} | {:.4} | {:.4} | {:.4} | {:.4} | {:+.4} | {verdict} |", b.valid, b.test, b.range, b.rate, diff);
        if best.map(|(_, v)| b.valid < v).unwrap_or(true) {
            best = Some((a, b.valid));
        }
    }
    let (ba, bv) = best.unwrap();
    let bb = &bands.iter().find(|(a, _)| *a == ba).unwrap().1;
    let diff = bb.test - lb.test;
    let wins = bv < lb.valid && diff < 0.0 && diff.abs() > 0.01 && diff.abs() > bb.range.max(lb.range);
    println!(
        "\nLowest 3-seed mean validation among D, R, G: {ba} ({bv:.4}; L {:.4}).\n**Selection carried to rungs 5 and 6: {}**\n",
        lb.valid,
        if wins { format!("arm {ba}") } else { "log-spaced (arm L) is kept".into() }
    );

    println!("## Stage 2 — trained time constants (seed 0, descriptive)\n");
    println!("| arm | valid | test | test spike rate | τ_m percentiles 5/25/50/75/95 | epoch 9→10 gain |\n|---|---|---|---|---|---|");
    let d0 = get("D-s0").unwrap();
    for (n, base, bt) in [("Dtau-s0", "D-s0", d0.test), ("Ltau-s0", "L-s0", l[0].test)] {
        let r = get(n).unwrap();
        println!(
            "| {n} | {:.4} | {:.4} | {:.4} | {} | {:.4} |",
            r.valid, r.test, r.rate, r.taus.replace(',', " / "), r.last_gain
        );
        println!("| ({base}, fixed) | | {bt:.4} | | | |");
    }
    let dt = get("Dtau-s0").unwrap();
    let gap = d0.test - l[0].test;
    println!(
        "\nSeed-0 gap D − L: {:+.4}. D-tau recovers {:+.4} of it ({:.0}%).\n",
        gap,
        d0.test - dt.test,
        if gap.abs() > 1e-9 { 100.0 * (d0.test - dt.test) / gap } else { f64::NAN }
    );

    println!("## Operations ledger (nJ per character)\n");
    println!("| model | test BPC | spikes per step | registered | spike-driven readout |\n|---|---|---|---|---|");
    let (r, d) = ledger(5.0, lb.rate);
    println!("| L (rung 3) | {:.4} | {:.1} | {:.1} | {:.1} |", lb.test, lb.rate * N as f64, r, d);
    for (a, b) in &bands {
        let (r, d) = ledger(if *a == "G" { 8.0 } else { 5.0 }, b.rate);
        println!("| {a} | {:.4} | {:.1} | {:.1} | {:.1} |", b.test, b.rate * N as f64, r, d);
    }
    println!("| GRU-64 (rung 3) | 2.236 | — | 64.1 | — |");
    println!("| GRU-128 (rung 3) | 2.018 | — | 238.8 | — |");
    println!("| GRU-292 (rung 3) | 1.850 | — | 1191.3 | — |");
}

fn main() {
    let path = std::env::args().nth(1).expect("usage: rung4 <text8 path> <pair|leg|report>");
    let mode = std::env::args().nth(2).expect("usage: rung4 <text8 path> <pair|leg|report>");
    if mode == "report" {
        return report();
    }
    let chars = load_subset(std::path::Path::new(&path)).expect("corpus");
    std::fs::create_dir_all("results").unwrap();
    match mode.as_str() {
        "pair" => {
            // Gate G0 first: nothing else in this chain runs if it fails.
            let chk = run_arm("L-check-s0", Spectrum::LogSpaced, false, 0, &chars);
            assert!(
                (chk.valid - G0_VALID).abs() < 5e-5 && (chk.test - G0_TEST).abs() < 5e-5,
                "GATE G0 FAILED: valid {} test {}", chk.valid, chk.test
            );
            eprintln!("G0 PASS: valid {:.5} test {:.5}", chk.valid, chk.test);
            for seed in 0..3 {
                run_arm(&format!("D-s{seed}"), Spectrum::Shared8, false, seed, &chars);
                run_arm(&format!("R-s{seed}"), Spectrum::Resonator, false, seed, &chars);
            }
            run_arm("Dtau-s0", Spectrum::Shared8, true, 0, &chars);
            run_arm("Ltau-s0", Spectrum::LogSpaced, true, 0, &chars);
        }
        "leg" => {
            for seed in 0..3 {
                run_arm(&format!("G-s{seed}"), Spectrum::Legendre, false, seed, &chars);
            }
        }
        m => panic!("unknown mode {m}"),
    }
}
