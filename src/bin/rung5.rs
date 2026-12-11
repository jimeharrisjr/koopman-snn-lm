//! Rung 5 (token-dependent decay) and the 1024-neuron schedule check.
//! Protocol: docs/25-rung5-preregistration.md.
//!
//! usage: rung5 <text8 path> <a|long|report>
//!   a       gate G0 (E seed 0 at N = 256 again), then arm A at N = 256 and
//!           N = 512, seeds 0–2
//!   long    Part B: arm E at N = 1024, seed 0, 20 epochs
//!   report  Markdown summary on stdout once every run is in the tables
//! One line per finished run is appended to results/rung5-arms.tsv.
//! Arm E is read from results/sweep-arms.tsv and results/rung4c-arms.tsv.

use koopman_snn_lm::common::lr_at;
use koopman_snn_lm::corpus::{load_subset, SUBSET, TRAIN_END, VALID_END, V};
use koopman_snn_lm::encoding::Encoding;
use koopman_snn_lm::snn::{
    calibrated_opts, eval_crate, eval_mirror, mirror_matches_crate, token_matches_crate, Model, ModelCfg, Opts,
    Spectrum, Trainer,
};
use std::io::Write;
use std::time::Instant;

const LR0: f32 = 0.01;
const TSV: &str = "results/rung5-arms.tsv";
/// E seed 0 at N = 256 as recorded in results/sweep-arms.tsv, for gate G0.
const G0_VALID: f64 = 2.20075804902959;
const G0_TEST: f64 = 2.172268316804705;

#[derive(Clone, Debug)]
struct Res {
    name: String,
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
                valid: f[3].parse().unwrap(),
                test: f[4].parse().unwrap(),
                se: f[5].parse().unwrap(),
                rate: f[6].parse().unwrap(),
                last_gain: f[7].parse().unwrap(),
            }
        })
        .collect()
}

fn opts(tok: bool) -> Opts {
    Opts { tau_s: 0.25, tau_lo: 0.3, token_tau: tok, ..Opts::default() }
}

fn cfg(n: usize, seed: u64) -> ModelCfg {
    ModelCfg { n, enc: Encoding::OneHot, rho0: 0.5, g_in: 1.0, k: 0, seed }
}

/// Arm A (`tok`) is scored by the mirror; arm E by the crate, as before.
fn score(m: &Model, chars: &[u8], start: usize, ranges: &[std::ops::Range<usize>]) -> Vec<koopman_snn_lm::snn::Score> {
    if m.tok() { eval_mirror(m, chars, start, ranges) } else { eval_crate(m, chars, start, ranges).expect("eval") }
}

fn run_arm(name: &str, n: usize, seed: u64, tok: bool, epochs: usize, save: Option<String>, chars: &[u8]) -> Res {
    if let Some(r) = load(TSV).into_iter().find(|r| r.name == name) {
        eprintln!("[{name}] already done, skipping");
        return r;
    }
    let t0 = Instant::now();
    let (mut m, rate0) =
        calibrated_opts(cfg(n, seed), Spectrum::Shared8, true, &opts(tok), &chars[..20_000], 1000, 0.1).expect("build");
    let g1 = score(&m, chars, 0, &[1..50_000])[0].bpc;
    assert!((g1 - (V as f64).log2()).abs() < 1e-9, "GATE G1 FAILED for {name}: {g1}");
    let trained = m.n_params() + if tok { m.ltok.len() } else { m.taus_m.len() };
    eprintln!("[{name}] N {n} params {trained} g_in {:.4} initial rate {:.4}; G1 {:.4} PASS", m.cfg.g_in, rate0, g1);
    let mut tr = Trainer::new(&m, 64, 64, 12);
    let mut curve: Vec<f64> = Vec::new();
    for e in 0..epochs {
        let lr = lr_at(e, epochs, LR0) as f64;
        let (bpc, rate) = tr.epoch(&mut m, &chars[..TRAIN_END], lr);
        let v = score(&m, chars, 8_900_000, &[TRAIN_END..VALID_END])[0];
        eprintln!(
            "[{name}] epoch {:2} lr {:.5} train {:.4} rate {:.4} | monitor valid {:.4} | {:.0} s",
            e + 1, lr, bpc, rate, v.bpc, t0.elapsed().as_secs_f64()
        );
        curve.push(v.bpc);
    }
    let gate = if tok {
        // G2b: on a constant-character sequence the operator is fixed and the crate can step it.
        let mut spiked = 0;
        for u in 0..V as u8 {
            let (same, any) = token_matches_crate(&m, u, 2000).expect("gate");
            assert!(same, "GATE G2b FAILED for {name}, character {u}");
            spiked += any as usize;
        }
        format!("G2b PASS ({spiked} of {V} characters spiking)")
    } else {
        assert!(mirror_matches_crate(&m, &chars[..20_000]).expect("gate"), "GATE G2 FAILED for {name}");
        // G2a: the mirror scores arm E as the crate does.
        let (c, mi) = (eval_crate(&m, chars, 9_400_000, &[VALID_END..SUBSET]).expect("eval")[0], eval_mirror(&m, chars, 9_400_000, &[VALID_END..SUBSET])[0]);
        assert!((c.bpc - mi.bpc).abs() < 1e-12, "GATE G2a FAILED for {name}: {} vs {}", c.bpc, mi.bpc);
        "G2 PASS, G2a PASS".to_string()
    };
    if let Some(p) = save {
        std::fs::create_dir_all("models/rung5").unwrap();
        m.save(&p).unwrap();
    }
    let sc = score(&m, chars, 0, &[TRAIN_END..VALID_END, VALID_END..SUBSET]);
    let res = Res {
        name: name.into(),
        valid: sc[0].bpc,
        test: sc[1].bpc,
        se: sc[1].se,
        rate: sc[1].rate,
        last_gain: curve[epochs - 2] - curve[epochs - 1],
    };
    eprintln!(
        "[{name}] FINAL valid {:.5} test {:.5} (SE {:.4}) rate {:.4} | {gate} | {:.0} s",
        res.valid, res.test, res.se, res.rate, t0.elapsed().as_secs_f64()
    );
    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(TSV).unwrap();
    writeln!(
        f,
        "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
        res.name, trained, m.cfg.g_in, res.valid, res.test, res.se, res.rate, res.last_gain,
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

/// Registered ledger energy of the SNN, nJ per character.
fn snn_ledger(n: usize, rate: f64) -> f64 {
    let n = n as f64;
    (4.5 * 32.0 * n + 0.9 * (1.0 + rate * n) * n) / 1000.0
}

/// Ledger energy of a GRU, nJ per character.
fn gru_ledger(h: usize) -> f64 {
    let h = h as f64;
    (4.5 * (3.0 * h * h + 30.0 * h) + 0.9 * 3.0 * h) / 1000.0
}

struct Gru {
    h: usize,
    params: usize,
    tests: Vec<f64>,
}
impl Gru {
    fn mean(&self) -> f64 {
        self.tests.iter().sum::<f64>() / self.tests.len() as f64
    }
    fn best(&self) -> f64 {
        self.tests.iter().cloned().fold(f64::MAX, f64::min)
    }
}

/// The three seeds of each GRU size at the learning rate chosen on seed 0's validation BPC.
fn grus() -> Vec<Gru> {
    // hidden, lr0, seed, params, valid, test
    let mut rows: Vec<(usize, String, u64, usize, f64, f64)> = Vec::new();
    for p in ["results/rung3-gru.tsv", "results/sweep-gru.tsv"] {
        let Ok(s) = std::fs::read_to_string(p) else { continue };
        for l in s.lines().filter(|l| !l.is_empty()) {
            let f: Vec<&str> = l.split('\t').collect();
            rows.push((f[0].parse().unwrap(), f[1].into(), f[2].parse().unwrap(), f[3].parse().unwrap(), f[4].parse().unwrap(), f[5].parse().unwrap()));
        }
    }
    let mut out = Vec::new();
    for h in [32usize, 64, 128, 292] {
        let Some(best) = rows.iter().filter(|r| r.0 == h && r.2 == 0).min_by(|a, b| a.4.total_cmp(&b.4)) else { continue };
        let mut sel: Vec<_> = rows.iter().filter(|r| r.0 == h && r.1 == best.1).collect();
        sel.sort_by_key(|r| r.2);
        if sel.len() == 3 {
            out.push(Gru { h, params: best.3, tests: sel.iter().map(|r| r.5).collect() });
        }
    }
    out
}

/// GRU energy at test BPC `bpc`: log energy linear in BPC between adjacent sizes.
/// `pts` are (bpc, nJ), any order. None outside the GRU range.
fn gru_energy_at(pts: &[(f64, f64)], bpc: f64) -> Option<f64> {
    let mut p = pts.to_vec();
    p.sort_by(|a, b| a.0.total_cmp(&b.0));
    p.windows(2).find(|w| bpc >= w[0].0 && bpc <= w[1].0).map(|w| {
        let f = (bpc - w[0].0) / (w[1].0 - w[0].0);
        (w[0].1.ln() + f * (w[1].1.ln() - w[0].1.ln())).exp()
    })
}

fn stats(rs: &[Res]) -> (f64, f64, f64, f64, f64) {
    // mean valid, mean test, worst test, range, mean rate
    let t: Vec<f64> = rs.iter().map(|r| r.test).collect();
    let (mn, mx) = (t.iter().cloned().fold(f64::MAX, f64::min), t.iter().cloned().fold(f64::MIN, f64::max));
    let k = rs.len() as f64;
    (rs.iter().map(|r| r.valid).sum::<f64>() / k, t.iter().sum::<f64>() / k, mx, mx - mn, rs.iter().map(|r| r.rate).sum::<f64>() / k)
}

fn report() {
    let mut done = load(TSV);
    done.extend(load("results/sweep-arms.tsv"));
    done.extend(load("results/rung4c-arms.tsv").into_iter().filter(|r| r.name.starts_with("E-s")).map(|mut r| {
        r.name = r.name.replace("E-s", "E512-s");
        r
    }));
    let get = |name: &str| done.iter().find(|r| r.name == name).cloned();
    let g = grus();
    let mean_pts: Vec<(f64, f64)> = g.iter().map(|x| (x.mean(), gru_ledger(x.h))).collect();
    let best_pts: Vec<(f64, f64)> = g.iter().map(|x| (x.best(), gru_ledger(x.h))).collect();
    println!("# Rung 5 and the 1024-neuron schedule check\n");
    if let Some(chk) = get("E256-check-s0") {
        println!(
            "G0 regression (E seed 0 at N = 256 through the rung 5 binary): valid {:.5} (recorded {:.5}), test {:.5} (recorded {:.5})  {}\n",
            chk.valid, G0_VALID, chk.test, G0_TEST,
            if (chk.valid - G0_VALID).abs() < 5e-5 && (chk.test - G0_TEST).abs() < 5e-5 { "PASS" } else { "FAIL" }
        );
    }
    println!("## Part A — per-seed results\n\n| run | valid | test | test SE | spike rate | last-epoch gain |\n|---|---|---|---|---|---|");
    let mut complete = true;
    let mut table = Vec::new();
    for n in [256usize, 512] {
        for arm in ["E", "A"] {
            let rs: Vec<Res> = (0..3).filter_map(|s| get(&format!("{arm}{n}-s{s}"))).collect();
            for r in &rs {
                println!(
                    "| {} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4}{} |",
                    r.name, r.valid, r.test, r.se, r.rate, r.last_gain,
                    if r.last_gain >= 0.003 { " (not converged)" } else { "" }
                );
            }
            if rs.len() == 3 { table.push((n, arm, stats(&rs))) } else { complete = false }
        }
    }
    println!("\n## Part A — registered statistics\n\n| N | arm | mean valid | mean test | seed range | spike rate | ledger nJ | GRU nJ at equal BPC | mean ratio | conservative ratio | margin (≤ 0.5) |\n|---|---|---|---|---|---|---|---|---|---|---|");
    for &(n, arm, (valid, test, worst, range, rate)) in &table {
        let e = snn_ledger(n, rate);
        let mr = gru_energy_at(&mean_pts, test).map(|ge| (ge, e / ge));
        let cr = gru_energy_at(&best_pts, worst).map(|ge| e / ge);
        println!(
            "| {n} | {arm} | {valid:.4} | {test:.4} | {range:.4} | {rate:.4} | {e:.1} | {} | {} | {} | {} |",
            mr.map(|x| format!("{:.1}", x.0)).unwrap_or("—".into()),
            mr.map(|x| format!("{:.3}", x.1)).unwrap_or("—".into()),
            cr.map(|x| format!("{x:.3}")).unwrap_or("—".into()),
            match cr { Some(r) if r <= 0.5 => "met", Some(_) => "not met", None => "not testable" }
        );
    }
    println!("\n## Part A — the rung's test\n");
    let mut pass = complete;
    for n in [256usize, 512] {
        let f = |arm: &str| table.iter().find(|t| t.0 == n && t.1 == arm).map(|t| t.2);
        if let (Some(e), Some(a)) = (f("E"), f("A")) {
            let (d, band) = (e.1 - a.1, e.3.max(a.3));
            let better = d > 0.01 && d > band;
            pass &= better;
            println!(
                "N = {n}: E {:.4}, A {:.4}; A better by {d:+.4}; larger seed range {band:.4}. A {} E by the rule.",
                e.1, a.1,
                if better { "is better than" } else if d < -0.01 && -d > band { "is worse than" } else { "does not differ from" }
            );
        }
    }
    if complete {
        println!("\nRung 5 {}.", if pass { "PASSES: A is better than E by the rule at both sizes" } else { "does NOT pass: the gain is inside the seed band at one size or both" });
    } else {
        println!("\nPart A is not complete.");
    }

    println!("\n## Part A — learned time constants (arm A)\n");
    let alphabet = "_abcdefghijklmnopqrstuvwxyz";
    for n in [256usize, 512] {
        for s in 0..3u64 {
            let p = format!("models/rung5/A{n}-s{s}.bin");
            let Ok(m) = Model::load_opts(cfg(n, s), Spectrum::Shared8, true, &opts(true), &p) else { continue };
            let med = |xs: &[f64]| {
                let mut t = xs.to_vec();
                t.sort_by(|a, b| a.total_cmp(b));
                t[t.len() / 2]
            };
            let mut per: Vec<(char, f64)> =
                (0..V).map(|u| (alphabet.as_bytes()[u] as char, med(&m.taus_for_token(u)))).collect();
            let ratios: Vec<f64> = (0..n)
                .map(|j| {
                    let ts: Vec<f64> = (0..V).map(|u| m.ttok[u * n + j]).collect();
                    ts.iter().cloned().fold(f64::MIN, f64::max) / ts.iter().cloned().fold(f64::MAX, f64::min)
                })
                .collect();
            let all = med(&m.ttok);
            per.sort_by(|a, b| a.1.total_cmp(&b.1));
            println!(
                "A{n}-s{s}: median τ_m over all characters and neurons {all:.3}; per neuron, largest ÷ smallest τ_m across characters: percentiles 5/25/50/75/95 = {}; share at the lower clamp {:.3}.\n  Median τ_m by character, shortest first: {}\n",
                pct(&ratios),
                frac(&m.ttok, |t| t <= 0.3 * 1.01),
                per.iter().map(|(c, t)| format!("{c} {t:.2}")).collect::<Vec<_>>().join(", ")
            );
        }
    }

    println!("## Part B — N = 1024, seed 0, 20 epochs\n");
    match (get("E1024-s0"), get("E1024x20-s0")) {
        (Some(short), Some(long)) => {
            println!("| run | valid | test | spike rate | last-epoch gain | ledger nJ | GRU nJ at equal BPC | ratio |\n|---|---|---|---|---|---|---|---|");
            for (label, r) in [("10 epochs (docs/20)", &short), ("20 epochs", &long)] {
                let e = snn_ledger(1024, r.rate);
                let ge = gru_energy_at(&mean_pts, r.test);
                println!(
                    "| {label} | {:.4} | {:.4} | {:.4} | {:.4} | {e:.1} | {} | {} |",
                    r.valid, r.test, r.rate, r.last_gain,
                    ge.map(|g| format!("{g:.1}")).unwrap_or("—".into()),
                    ge.map(|g| format!("{:.3}", e / g)).unwrap_or("—".into())
                );
            }
            let d = short.test - long.test;
            println!("\n20 epochs is lower by {d:+.4} (threshold 0.011): {}.", if d > 0.011 { "under-trained by the rule" } else { "not under-trained by the rule" });
        }
        _ => println!("Part B is not complete."),
    }
}

fn main() {
    let usage = "usage: rung5 <text8 path> <a|long|report>";
    let path = std::env::args().nth(1).expect(usage);
    let mode = std::env::args().nth(2).expect(usage);
    if mode == "report" {
        return report();
    }
    let chars = load_subset(std::path::Path::new(&path)).expect("corpus");
    match mode.as_str() {
        "a" => {
            let chk = run_arm("E256-check-s0", 256, 0, false, 10, None, &chars);
            assert!(
                (chk.valid - G0_VALID).abs() < 5e-5 && (chk.test - G0_TEST).abs() < 5e-5,
                "GATE G0 FAILED: valid {} test {}", chk.valid, chk.test
            );
            eprintln!("G0 PASS: valid {:.5} test {:.5}", chk.valid, chk.test);
            for n in [256, 512] {
                for seed in 0..3 {
                    run_arm(&format!("A{n}-s{seed}"), n, seed, true, 10, Some(format!("models/rung5/A{n}-s{seed}.bin")), &chars);
                }
            }
        }
        "long" => {
            run_arm("E1024x20-s0", 1024, 0, false, 20, Some("models/rung5/E1024x20-s0.bin".into()), &chars);
        }
        m => panic!("unknown mode {m}"),
    }
}
