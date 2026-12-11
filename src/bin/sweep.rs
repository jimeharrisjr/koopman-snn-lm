//! Size sweep of the adopted operator (arm E).
//! Protocol: docs/19-size-sweep-preregistration.md.
//!
//! usage: sweep <text8 path> <a|b|report>
//!   a       gate G0 (E seed 0 at N = 512 again), then N = 1024 seeds 0 and 1
//!   b       N = 1024 seed 2, then N = 128 and N = 256, seeds 0–2
//!   report  Markdown summary on stdout once every run is in the tables
//! One line per finished run is appended to results/sweep-arms.tsv.
//! N = 512 is read from results/rung4c-arms.tsv (runs E-s0..2).

use koopman_snn_lm::common::lr_at;
use koopman_snn_lm::corpus::{load_subset, SUBSET, TRAIN_END, VALID_END, V};
use koopman_snn_lm::encoding::Encoding;
use koopman_snn_lm::snn::{
    calibrated_opts, eval_crate, mirror_matches_crate, Model, ModelCfg, Opts, Spectrum, Trainer,
    TAU_TRAIN_HI,
};
use std::io::Write;
use std::time::Instant;

const EPOCHS: usize = 10;
const LR0: f32 = 0.01;
const TSV: &str = "results/sweep-arms.tsv";
const TSV_512: &str = "results/rung4c-arms.tsv";
const SIZES: [usize; 4] = [128, 256, 512, 1024];
/// E seed 0 as recorded in results/rung4c-arms.tsv, for gate G0.
const G0_VALID: f64 = 2.056841975121863;
const G0_TEST: f64 = 2.0312552500047523;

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

fn e_opts() -> Opts {
    Opts { tau_s: 0.25, tau_lo: 0.3, ..Opts::default() }
}

fn cfg(n: usize, seed: u64) -> ModelCfg {
    ModelCfg { n, enc: Encoding::OneHot, rho0: 0.5, g_in: 1.0, k: 0, seed }
}

fn model_path(n: usize, seed: u64) -> String {
    if n == 512 { format!("models/rung4/E-s{seed}.bin") } else { format!("models/sweep/E{n}-s{seed}.bin") }
}

fn run_arm(name: &str, n: usize, seed: u64, save: Option<String>, chars: &[u8]) -> Res {
    if let Some(r) = load(TSV).into_iter().find(|r| r.name == name) {
        eprintln!("[{name}] already done, skipping");
        return r;
    }
    let t0 = Instant::now();
    let opts = e_opts();
    let (mut m, rate0) =
        calibrated_opts(cfg(n, seed), Spectrum::Shared8, true, &opts, &chars[..20_000], 1000, 0.1).expect("build");
    let g1 = eval_crate(&m, chars, 0, &[1..50_000]).expect("eval")[0].bpc;
    assert!((g1 - (V as f64).log2()).abs() < 1e-9, "GATE G1 FAILED for {name}: {g1}");
    let trained = m.n_params() + m.taus_m.len();
    eprintln!("[{name}] N {n} params {trained} g_in {:.4} initial rate {:.4}; G1 {:.4} PASS", m.cfg.g_in, rate0, g1);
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
    if let Some(p) = save {
        std::fs::create_dir_all("models/sweep").unwrap();
        m.save(&p).unwrap();
    }
    let sc = eval_crate(&m, chars, 0, &[TRAIN_END..VALID_END, VALID_END..SUBSET]).expect("eval");
    let res = Res {
        name: name.into(),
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

fn report() {
    let mut done = load(TSV);
    done.extend(load(TSV_512).into_iter().filter(|r| r.name.starts_with("E-s")).map(|mut r| {
        r.name = r.name.replace("E-s", "E512-s");
        r
    }));
    let get = |name: &str| done.iter().find(|r| r.name == name).cloned();
    let mut need = vec!["E512-check-s0".to_string()];
    for n in SIZES {
        for s in 0..3 {
            need.push(format!("E{n}-s{s}"));
        }
    }
    let missing: Vec<&String> = need.iter().filter(|n| get(n).is_none()).collect();
    let g = grus();
    if !missing.is_empty() || g.len() != 4 {
        eprintln!("not finished: {missing:?}; GRU sizes complete: {:?}", g.iter().map(|g| g.h).collect::<Vec<_>>());
        std::process::exit(2);
    }
    let chk = get("E512-check-s0").unwrap();
    println!("# Size sweep of the adopted operator\n\n## Gates\n");
    println!(
        "G0 regression (E seed 0 at N = 512 through the sweep binary): valid {:.5} (recorded {:.5}), test {:.5} (recorded {:.5})  {}",
        chk.valid, G0_VALID, chk.test, G0_TEST,
        if (chk.valid - G0_VALID).abs() < 5e-5 && (chk.test - G0_TEST).abs() < 5e-5 { "PASS" } else { "FAIL" }
    );
    println!("G1, G2: PASS for every run (the run aborts otherwise). G5: `cargo test` before training.\n");

    println!("## Per-seed results\n\n| run | valid | test | test SE | spike rate | epoch 9→10 gain |\n|---|---|---|---|---|---|");
    // per size: (n, mean valid, mean test, worst test, range, rate)
    let mut sizes = Vec::new();
    for n in SIZES {
        let rs: Vec<Res> = (0..3).map(|s| get(&format!("E{n}-s{s}")).unwrap()).collect();
        for r in &rs {
            println!(
                "| {} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4}{} |",
                r.name, r.valid, r.test, r.se, r.rate, r.last_gain,
                if r.last_gain >= 0.003 { " (not converged)" } else { "" }
            );
        }
        let t: Vec<f64> = rs.iter().map(|r| r.test).collect();
        let (mn, mx) = (t.iter().cloned().fold(f64::MAX, f64::min), t.iter().cloned().fold(f64::MIN, f64::max));
        sizes.push((
            n,
            rs.iter().map(|r| r.valid).sum::<f64>() / 3.0,
            t.iter().sum::<f64>() / 3.0,
            mx,
            mx - mn,
            rs.iter().map(|r| r.rate).sum::<f64>() / 3.0,
        ));
    }

    println!("\n## GRU baselines\n\n| model | parameters | seeds' test BPC | mean | best | ledger nJ |\n|---|---|---|---|---|---|");
    for x in &g {
        println!(
            "| GRU-{} | {} | {} | {:.4} | {:.4} | {:.1} |",
            x.h, x.params,
            x.tests.iter().map(|t| format!("{t:.4}")).collect::<Vec<_>>().join(", "),
            x.mean(), x.best(), gru_ledger(x.h)
        );
    }
    let mean_pts: Vec<(f64, f64)> = g.iter().map(|x| (x.mean(), gru_ledger(x.h))).collect();
    let best_pts: Vec<(f64, f64)> = g.iter().map(|x| (x.best(), gru_ledger(x.h))).collect();

    println!("\n## Registered statistics\n\n| N | parameters | mean valid | mean test | seed range | spike rate | spikes per step | ledger nJ | GRU nJ at equal BPC | mean ratio | conservative ratio | margin (≤ 0.5) |\n|---|---|---|---|---|---|---|---|---|---|---|---|");
    let mut ratios = Vec::new();
    for &(n, valid, test, worst, range, rate) in &sizes {
        let e = snn_ledger(n, rate);
        let (ge, mr) = match gru_energy_at(&mean_pts, test) {
            Some(ge) => (format!("{ge:.1}"), Some(e / ge)),
            None => ("outside the GRU range".into(), None),
        };
        let cr = gru_energy_at(&best_pts, worst).map(|ge| e / ge);
        ratios.push((n, mr));
        let f = |r: Option<f64>| r.map(|r| format!("{r:.3}")).unwrap_or("—".into());
        println!(
            "| {n} | {} | {valid:.4} | {test:.4} | {range:.4} | {rate:.4} | {:.1} | {e:.1} | {ge} | {} | {} | {} |",
            n * n + 55 * n + 27, rate * n as f64, f(mr), f(cr),
            match cr { Some(r) if r <= 0.5 => "met", Some(_) => "not met", None => "not testable" }
        );
    }
    let r = |n: usize| ratios.iter().find(|x| x.0 == n).unwrap().1;
    match (r(256), r(1024)) {
        (Some(a), Some(b)) => println!(
            "\nTrend: mean ratio {a:.3} at N = 256, {b:.3} at N = 1024: the ratio {} with size.",
            if b < a - 0.05 { "improves" } else { "does not improve" }
        ),
        _ => println!("\nTrend: not testable (a ratio is outside the GRU range)."),
    }

    println!("\n## Matched-parameter comparison (descriptive)\n\n| SNN | GRU | parameters | SNN test | GRU test | difference | ledger ratio |\n|---|---|---|---|---|---|---|");
    for (n, h) in [(128usize, 64usize), (256, 128), (512, 292)] {
        let s = sizes.iter().find(|s| s.0 == n).unwrap();
        let x = g.iter().find(|x| x.h == h).unwrap();
        println!(
            "| N = {n} | GRU-{h} | {} and {} | {:.4} | {:.4} | {:+.4} | {:.3} |",
            n * n + 55 * n + 27, x.params, s.2, x.mean(), s.2 - x.mean(), snn_ledger(n, s.5) / gru_ledger(h)
        );
    }

    println!("\n## Learned time constants\n\n| run | τ_m percentiles 5 / 25 / 50 / 75 / 95 | within 1% of lower clamp | within 1% of upper clamp |\n|---|---|---|---|");
    for n in SIZES {
        for s in 0..3 {
            let m = Model::load_opts(cfg(n, s), Spectrum::Shared8, true, &e_opts(), &model_path(n, s)).expect("model file");
            println!(
                "| E{n}-s{s} | {} | {:.3} | {:.3} |",
                pct(&m.taus_m),
                frac(&m.taus_m, |t| t <= 0.3 * 1.01),
                frac(&m.taus_m, |t| t >= TAU_TRAIN_HI / 1.01)
            );
        }
    }
}

fn main() {
    let usage = "usage: sweep <text8 path> <a|b|report>";
    let path = std::env::args().nth(1).expect(usage);
    let mode = std::env::args().nth(2).expect(usage);
    if mode == "report" {
        return report();
    }
    let chars = load_subset(std::path::Path::new(&path)).expect("corpus");
    let go = |n: usize, seed: u64| run_arm(&format!("E{n}-s{seed}"), n, seed, Some(model_path(n, seed)), &chars);
    match mode.as_str() {
        "a" => {
            let chk = run_arm("E512-check-s0", 512, 0, None, &chars);
            assert!(
                (chk.valid - G0_VALID).abs() < 5e-5 && (chk.test - G0_TEST).abs() < 5e-5,
                "GATE G0 FAILED: valid {} test {}", chk.valid, chk.test
            );
            eprintln!("G0 PASS: valid {:.5} test {:.5}", chk.valid, chk.test);
            go(1024, 0);
            go(1024, 1);
        }
        "b" => {
            go(1024, 2);
            for n in [128, 256] {
                for seed in 0..3 {
                    go(n, seed);
                }
            }
        }
        m => panic!("unknown mode {m}"),
    }
}
