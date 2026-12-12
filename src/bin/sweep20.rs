//! Size sweep of arm E at 20 epochs.
//! Protocol: docs/27-size-sweep-20-epochs-preregistration.md.
//!
//! usage: sweep20 <text8 path> <a|b|report>
//!   a       gate G0 (E seed 0 at N = 128, 10 epochs), then N = 1024 seed 1
//!           and N = 512 seeds 0–2
//!   b       N = 1024 seed 2, then N = 256 and N = 128, seeds 0–2
//!   report  Markdown summary on stdout once every run is in the tables
//! One line per finished run is appended to results/sweep20-arms.tsv.
//! N = 1024 seed 0 at 20 epochs is `E1024x20-s0` in results/rung5-arms.tsv.

use koopman_snn_lm::common::lr_at;
use koopman_snn_lm::corpus::{load_subset, SUBSET, TRAIN_END, VALID_END, V};
use koopman_snn_lm::encoding::Encoding;
use koopman_snn_lm::snn::{
    calibrated_opts, eval_crate, eval_mirror, mirror_matches_crate, Model, ModelCfg, Opts, Spectrum, Trainer,
};
use std::io::Write;
use std::time::Instant;

const LR0: f32 = 0.01;
const TSV: &str = "results/sweep20-arms.tsv";
const SIZES: [usize; 4] = [128, 256, 512, 1024];
/// E seed 0 at N = 128 as recorded in results/sweep-arms.tsv, for gate G0.
const G0_VALID: f64 = 2.4071731666446103;
const G0_TEST: f64 = 2.3578182007574227;

#[derive(Clone, Debug)]
struct Res {
    name: String,
    valid: f64,
    test: f64,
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
                rate: f[6].parse().unwrap(),
                last_gain: f[7].parse().unwrap(),
            }
        })
        .collect()
}

fn opts() -> Opts {
    Opts { tau_s: 0.25, tau_lo: 0.3, ..Opts::default() }
}

fn cfg(n: usize, seed: u64) -> ModelCfg {
    ModelCfg { n, enc: Encoding::OneHot, rho0: 0.5, g_in: 1.0, k: 0, seed }
}

fn model_path(n: usize, seed: u64) -> String {
    if n == 1024 && seed == 0 { "models/rung5/E1024x20-s0.bin".into() } else { format!("models/sweep20/E{n}x20-s{seed}.bin") }
}

fn run_arm(name: &str, n: usize, seed: u64, epochs: usize, save: Option<String>, chars: &[u8]) -> Res {
    if let Some(r) = load(TSV).into_iter().find(|r| r.name == name) {
        eprintln!("[{name}] already done, skipping");
        return r;
    }
    let t0 = Instant::now();
    let (mut m, rate0) =
        calibrated_opts(cfg(n, seed), Spectrum::Shared8, true, &opts(), &chars[..20_000], 1000, 0.1).expect("build");
    let g1 = eval_crate(&m, chars, 0, &[1..50_000]).expect("eval")[0].bpc;
    assert!((g1 - (V as f64).log2()).abs() < 1e-9, "GATE G1 FAILED for {name}: {g1}");
    let trained = m.n_params() + m.taus_m.len();
    eprintln!("[{name}] N {n} params {trained} g_in {:.4} initial rate {:.4}; G1 {:.4} PASS", m.cfg.g_in, rate0, g1);
    let mut tr = Trainer::new(&m, 64, 64, 12);
    let mut curve: Vec<f64> = Vec::new();
    for e in 0..epochs {
        let lr = lr_at(e, epochs, LR0) as f64;
        let (bpc, rate) = tr.epoch(&mut m, &chars[..TRAIN_END], lr);
        let v = eval_crate(&m, chars, 8_900_000, &[TRAIN_END..VALID_END]).expect("eval")[0];
        eprintln!(
            "[{name}] epoch {:2} lr {:.5} train {:.4} rate {:.4} | monitor valid {:.4} | {:.0} s",
            e + 1, lr, bpc, rate, v.bpc, t0.elapsed().as_secs_f64()
        );
        curve.push(v.bpc);
    }
    assert!(mirror_matches_crate(&m, &chars[..20_000]).expect("gate"), "GATE G2 FAILED for {name}");
    let (c, mi) = (
        eval_crate(&m, chars, 9_400_000, &[VALID_END..SUBSET]).expect("eval")[0],
        eval_mirror(&m, chars, 9_400_000, &[VALID_END..SUBSET])[0],
    );
    assert!((c.bpc - mi.bpc).abs() < 1e-12, "GATE G2a FAILED for {name}: {} vs {}", c.bpc, mi.bpc);
    if let Some(p) = save {
        std::fs::create_dir_all("models/sweep20").unwrap();
        m.save(&p).unwrap();
    }
    let sc = eval_crate(&m, chars, 0, &[TRAIN_END..VALID_END, VALID_END..SUBSET]).expect("eval");
    let res = Res {
        name: name.into(),
        valid: sc[0].bpc,
        test: sc[1].bpc,
        rate: sc[1].rate,
        last_gain: curve[epochs - 2] - curve[epochs - 1],
    };
    eprintln!(
        "[{name}] FINAL valid {:.5} test {:.5} (SE {:.4}) rate {:.4} | G2 PASS, G2a PASS | {:.0} s",
        res.valid, res.test, sc[1].se, res.rate, t0.elapsed().as_secs_f64()
    );
    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(TSV).unwrap();
    writeln!(
        f,
        "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
        res.name, trained, m.cfg.g_in, res.valid, res.test, sc[1].se, res.rate, res.last_gain,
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

/// (hidden, test BPC of the three seeds) at the learning rate chosen on seed 0's validation BPC.
fn grus() -> Vec<(usize, Vec<f64>)> {
    // hidden, lr0, seed, valid, test
    let mut rows: Vec<(usize, String, u64, f64, f64)> = Vec::new();
    for p in ["results/rung3-gru.tsv", "results/sweep-gru.tsv"] {
        let Ok(s) = std::fs::read_to_string(p) else { continue };
        for l in s.lines().filter(|l| !l.is_empty()) {
            let f: Vec<&str> = l.split('\t').collect();
            rows.push((f[0].parse().unwrap(), f[1].into(), f[2].parse().unwrap(), f[4].parse().unwrap(), f[5].parse().unwrap()));
        }
    }
    let mut out = Vec::new();
    for h in [32usize, 64, 128, 292] {
        let Some(best) = rows.iter().filter(|r| r.0 == h && r.2 == 0).min_by(|a, b| a.3.total_cmp(&b.3)) else { continue };
        let sel: Vec<f64> = rows.iter().filter(|r| r.0 == h && r.1 == best.1).map(|r| r.4).collect();
        if sel.len() == 3 {
            out.push((h, sel));
        }
    }
    out
}

/// GRU energy at test BPC `bpc`: log energy linear in BPC between adjacent sizes.
fn gru_energy_at(pts: &[(f64, f64)], bpc: f64) -> Option<f64> {
    let mut p = pts.to_vec();
    p.sort_by(|a, b| a.0.total_cmp(&b.0));
    p.windows(2).find(|w| bpc >= w[0].0 && bpc <= w[1].0).map(|w| {
        let f = (bpc - w[0].0) / (w[1].0 - w[0].0);
        (w[0].1.ln() + f * (w[1].1.ln() - w[0].1.ln())).exp()
    })
}

struct Stat {
    valid: f64,
    test: f64,
    worst: f64,
    range: f64,
    rate: f64,
}

fn stats(rs: &[Res]) -> Stat {
    let t: Vec<f64> = rs.iter().map(|r| r.test).collect();
    let (mn, mx) = (t.iter().cloned().fold(f64::MAX, f64::min), t.iter().cloned().fold(f64::MIN, f64::max));
    let k = rs.len() as f64;
    Stat {
        valid: rs.iter().map(|r| r.valid).sum::<f64>() / k,
        test: t.iter().sum::<f64>() / k,
        worst: mx,
        range: mx - mn,
        rate: rs.iter().map(|r| r.rate).sum::<f64>() / k,
    }
}

fn report() {
    let mut done = load(TSV);
    done.extend(load("results/rung5-arms.tsv").into_iter().filter(|r| r.name == "E1024x20-s0"));
    done.extend(load("results/sweep-arms.tsv"));
    done.extend(load("results/rung4c-arms.tsv").into_iter().filter(|r| r.name.starts_with("E-s")).map(|mut r| {
        r.name = r.name.replace("E-s", "E512-s");
        r
    }));
    let get = |name: &str| done.iter().find(|r| r.name == name).cloned();
    let g = grus();
    let mean_pts: Vec<(f64, f64)> = g.iter().map(|(h, t)| (t.iter().sum::<f64>() / 3.0, gru_ledger(*h))).collect();
    let best_pts: Vec<(f64, f64)> = g.iter().map(|(h, t)| (t.iter().cloned().fold(f64::MAX, f64::min), gru_ledger(*h))).collect();
    println!("# Size sweep at 20 epochs\n");
    if let Some(chk) = get("E128-check-s0") {
        println!(
            "G0 regression (E seed 0 at N = 128, 10 epochs, through this binary): valid {:.5} (recorded {:.5}), test {:.5} (recorded {:.5})  {}\n",
            chk.valid, G0_VALID, chk.test, G0_TEST,
            if (chk.valid - G0_VALID).abs() < 5e-5 && (chk.test - G0_TEST).abs() < 5e-5 { "PASS" } else { "FAIL" }
        );
    }
    println!("## Per-seed results, 20 epochs\n\n| run | valid | test | spike rate | last-epoch gain |\n|---|---|---|---|---|");
    let mut table: Vec<(usize, &str, Stat)> = Vec::new();
    let mut complete = true;
    for n in SIZES {
        let long: Vec<Res> = (0..3).filter_map(|s| get(&format!("E{n}x20-s{s}"))).collect();
        for r in &long {
            println!(
                "| {} | {:.4} | {:.4} | {:.4} | {:.4}{} |",
                r.name, r.valid, r.test, r.rate, r.last_gain,
                if r.last_gain >= 0.003 { " (not converged)" } else { "" }
            );
        }
        let short: Vec<Res> = (0..3).filter_map(|s| get(&format!("E{n}-s{s}"))).collect();
        if short.len() == 3 { table.push((n, "10", stats(&short))) }
        if long.len() == 3 { table.push((n, "20", stats(&long))) } else { complete = false }
    }
    println!("\n## Registered statistics (ratios against the 10-epoch GRU curve)\n\n| N | epochs | mean valid | mean test | seed range | spike rate | ledger nJ | GRU nJ at equal BPC | mean ratio | conservative ratio | conservative ≤ 0.5 |\n|---|---|---|---|---|---|---|---|---|---|---|");
    let mut ratio20: Vec<(usize, f64)> = Vec::new();
    let mut held = 0;
    for (n, ep, s) in &table {
        let e = snn_ledger(*n, s.rate);
        let mr = gru_energy_at(&mean_pts, s.test).map(|ge| (ge, e / ge));
        let cr = gru_energy_at(&best_pts, s.worst).map(|ge| e / ge);
        if *ep == "20" {
            if let Some(x) = mr { ratio20.push((*n, x.1)) }
            if matches!(cr, Some(r) if r <= 0.5) { held += 1 }
        }
        println!(
            "| {n} | {ep} | {:.4} | {:.4} | {:.4} | {:.4} | {e:.1} | {} | {} | {} | {} |",
            s.valid, s.test, s.range, s.rate,
            mr.map(|x| format!("{:.1}", x.0)).unwrap_or("—".into()),
            mr.map(|x| format!("{:.3}", x.1)).unwrap_or("—".into()),
            cr.map(|x| format!("{x:.3}")).unwrap_or("—".into()),
            match cr { Some(r) if r <= 0.5 => "yes", Some(_) => "no", None => "not testable" }
        );
    }
    if !complete {
        println!("\nThe sweep is not complete.");
        return;
    }
    println!("\nConservative ratio at most 0.5 at {held} of 4 sizes (20 epochs, against the 10-epoch GRU curve).");
    println!("\n## Gain from the longer schedule\n\n| N | 10-epoch mean test | 20-epoch mean test | gain | larger seed range | under-trained by the rule |\n|---|---|---|---|---|---|");
    for n in SIZES {
        let f = |ep: &str| table.iter().find(|t| t.0 == n && t.1 == ep).map(|t| &t.2);
        if let (Some(a), Some(b)) = (f("10"), f("20")) {
            let (d, band) = (a.test - b.test, a.range.max(b.range));
            println!("| {n} | {:.4} | {:.4} | {d:+.4} | {band:.4} | {} |", a.test, b.test, if d > 0.01 && d > band { "yes" } else { "no" });
        }
    }
    let r = |n: usize| ratio20.iter().find(|x| x.0 == n).map(|x| x.1);
    if let (Some(a), Some(b)) = (r(256), r(1024)) {
        println!(
            "\n## Trend\n\nMean ratio at N = 256: {a:.3}; at N = 1024: {b:.3}; lower by {:+.3} (threshold 0.05). The ratio {} with size by the rule.",
            a - b,
            if a - b > 0.05 { "improves" } else { "does not improve" }
        );
    }
    println!("\n## Learned time constants, 20 epochs\n\n| run | τ_m percentiles 5/25/50/75/95 | share at the lower clamp |\n|---|---|---|");
    for n in SIZES {
        for s in 0..3u64 {
            let Ok(m) = Model::load_opts(cfg(n, s), Spectrum::Shared8, true, &opts(), &model_path(n, s)) else { continue };
            let low = m.taus_m.iter().filter(|&&t| t <= 0.3 * 1.01).count() as f64 / n as f64;
            println!("| E{n}x20-s{s} | {} | {low:.3} |", pct(&m.taus_m));
        }
    }
}

fn main() {
    let usage = "usage: sweep20 <text8 path> <a|b|report>";
    let path = std::env::args().nth(1).expect(usage);
    let mode = std::env::args().nth(2).expect(usage);
    if mode == "report" {
        return report();
    }
    let chars = load_subset(std::path::Path::new(&path)).expect("corpus");
    let go = |n: usize, seed: u64| {
        run_arm(&format!("E{n}x20-s{seed}"), n, seed, 20, Some(model_path(n, seed)), &chars);
    };
    match mode.as_str() {
        "a" => {
            let chk = run_arm("E128-check-s0", 128, 0, 10, None, &chars);
            assert!(
                (chk.valid - G0_VALID).abs() < 5e-5 && (chk.test - G0_TEST).abs() < 5e-5,
                "GATE G0 FAILED: valid {} test {}", chk.valid, chk.test
            );
            eprintln!("G0 PASS: valid {:.5} test {:.5}", chk.valid, chk.test);
            go(1024, 1);
            (0..3).for_each(|s| go(512, s));
        }
        "b" => {
            go(1024, 2);
            for n in [256, 128] {
                (0..3).for_each(|s| go(n, s));
            }
        }
        m => panic!("unknown mode {m}"),
    }
}
