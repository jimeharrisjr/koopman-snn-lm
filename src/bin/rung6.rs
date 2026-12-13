//! Rung 6 (reduced-order inference) and the 40-epoch check.
//! Protocol: docs/31-rung6-preregistration.md.
//!
//! usage: rung6 <text8 path> compress <N> <seed> <threads>
//!        rung6 <text8 path> long40
//!        rung6 <text8 path> report
//!   compress  every Part A configuration for one 20-epoch arm E model;
//!             one line per configuration appended to results/rung6-arms.tsv
//!   long40    Part B: gate G0 (E seed 0 at N = 128, 10 epochs), then arm E at
//!             N = 512, seed 0, 40 epochs; lines in results/rung6-long.tsv
//!   report    Markdown summary on stdout

use koopman_snn_lm::common::lr_at;
use koopman_snn_lm::compress::{spike_gram, Dmdc, Svd};
use koopman_snn_lm::corpus::{load_subset, SUBSET, TRAIN_END, VALID_END, V};
use koopman_snn_lm::encoding::Encoding;
use koopman_snn_lm::snn::{
    calibrated_opts, eval_crate, eval_mirror, mirror_matches_crate, Model, ModelCfg, Opts, Spectrum, Trainer,
};
use std::io::Write;
use std::sync::Mutex;
use std::time::Instant;

const TSV: &str = "results/rung6-arms.tsv";
const SPECTRA: &str = "results/rung6-spectra.tsv";
const LONG: &str = "results/rung6-long.tsv";
const RANKS: [usize; 7] = [4, 8, 16, 32, 64, 128, 256];
const FT_RANKS: [usize; 4] = [8, 16, 32, 64];
const SCALES: [f64; 3] = [1.25, 1.5, 2.0];
const FT_LR: f64 = 0.000625;
const FIT_CHARS: usize = 1_000_000;
const G0_VALID: f64 = 2.4071731666446103;
const G0_TEST: f64 = 2.3578182007574227;

fn opts() -> Opts {
    Opts { tau_s: 0.25, tau_lo: 0.3, ..Opts::default() }
}

fn cfg(n: usize, seed: u64) -> ModelCfg {
    ModelCfg { n, enc: Encoding::OneHot, rho0: 0.5, g_in: 1.0, k: 0, seed }
}

fn model_path(n: usize, seed: u64) -> String {
    if n == 1024 && seed == 0 { "models/rung5/E1024x20-s0.bin".into() } else { format!("models/sweep20/E{n}x20-s{seed}.bin") }
}

fn rows(path: &str) -> Vec<Vec<String>> {
    let Ok(s) = std::fs::read_to_string(path) else { return Vec::new() };
    s.lines().filter(|l| !l.is_empty()).map(|l| l.split('\t').map(String::from).collect()).collect()
}

fn append(path: &str, line: &str) {
    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(path).unwrap();
    writeln!(f, "{line}").unwrap();
}

/// Recorded (valid, test) of a 20-epoch model.
fn recorded(name: &str) -> (f64, f64) {
    let r = rows("results/sweep20-arms.tsv")
        .into_iter()
        .chain(rows("results/rung5-arms.tsv"))
        .find(|r| r[0] == name)
        .unwrap_or_else(|| panic!("no recorded run {name}"));
    (r[3].parse().unwrap(), r[4].parse().unwrap())
}

/// Threshold raised to `c` times its value: for this linear layer, the same
/// as dividing every drive weight by `c`.
fn scaled(m: &Model, c: f64) -> Model {
    let mut x = m.clone();
    x.win.iter_mut().chain(x.wrec.iter_mut()).for_each(|w| *w /= c);
    x
}

/// Score `jobs` on up to `threads` threads; gate G2 on each; append to the table.
fn score_all(name: &str, jobs: Vec<(String, Model)>, chars: &[u8], threads: usize) {
    let queue = Mutex::new(jobs);
    std::thread::scope(|sc| {
        for _ in 0..threads {
            sc.spawn(|| loop {
                let Some((config, m)) = queue.lock().unwrap().pop() else { break };
                let t0 = Instant::now();
                assert!(mirror_matches_crate(&m, &chars[..20_000]).expect("gate"), "GATE G2 FAILED for {name} {config}");
                let s = eval_crate(&m, chars, 0, &[TRAIN_END..VALID_END, VALID_END..SUBSET]).expect("eval");
                eprintln!(
                    "[{name}] {config}: valid {:.5} test {:.5} rate {:.4} | G2 PASS | {:.0} s",
                    s[0].bpc, s[1].bpc, s[1].rate, t0.elapsed().as_secs_f64()
                );
                append(TSV, &format!("{name}\t{config}\t{}\t{}\t{}\t{}", s[0].bpc, s[1].bpc, s[1].se, s[1].rate));
            });
        }
    });
}

fn compress(n: usize, seed: u64, threads: usize, chars: &[u8]) {
    let name = format!("E{n}x20-s{seed}");
    let done: Vec<String> = rows(TSV).into_iter().filter(|r| r[0] == name).map(|r| r[1].clone()).collect();
    let todo = |c: &str| !done.iter().any(|d| d == c);
    let m = Model::load_opts(cfg(n, seed), Spectrum::Shared8, true, &opts(), &model_path(n, seed)).expect("model");
    let t0 = Instant::now();
    let gram = spike_gram(&m, &chars[..FIT_CHARS], 0);
    let (d, s) = (Dmdc::new(&m.wrec, &gram, n), Svd::new(&m.wrec, n));
    eprintln!("[{name}] factorized in {:.0} s", t0.elapsed().as_secs_f64());
    if !rows(SPECTRA).iter().any(|r| r[0] == name) {
        let f = |x: Vec<f64>| x.iter().map(|v| format!("{v:.6}")).collect::<Vec<_>>().join(",");
        append(
            SPECTRA,
            &format!(
                "{name}\t{}\t{}\t{}",
                f(RANKS.iter().map(|&r| d.share(r)).collect()),
                f(RANKS.iter().map(|&r| s.share(r)).collect()),
                f(s.s.iter().step_by(n / 32).cloned().collect())
            ),
        );
    }
    let with = |w: Vec<f64>| {
        let mut x = m.clone();
        x.wrec = w;
        x
    };

    // Not fine-tuned.
    let mut jobs: Vec<(String, Model)> = Vec::new();
    let mut push = |c: String, f: &dyn Fn() -> Model| {
        if todo(&c) {
            jobs.push((c, f()));
        }
    };
    push("ref".into(), &|| m.clone());
    for r in RANKS {
        push(format!("dmdc-{r}"), &|| with(d.rank(r)));
        push(format!("svd-{r}"), &|| with(s.rank(r)));
    }
    for c in SCALES {
        push(format!("thr-{c}"), &|| scaled(&m, c));
    }
    score_all(&name, jobs, chars, threads);
    // G0: the loaded model reproduces its recorded scores.
    let (rv, rt) = recorded(&name);
    let r = rows(TSV).into_iter().find(|r| r[0] == name && r[1] == "ref").expect("ref row");
    let (v, t): (f64, f64) = (r[2].parse().unwrap(), r[3].parse().unwrap());
    assert!((v - rv).abs() < 5e-5 && (t - rt).abs() < 5e-5, "GATE G0 FAILED for {name}: valid {v} test {t}");
    eprintln!("[{name}] G0 PASS: valid {v:.5} test {t:.5}");

    // Fine-tuned: one epoch at the last rate of the schedule.
    let mut starts: Vec<(String, Model, bool)> = vec![("ft-control".into(), m.clone(), false)];
    for r in FT_RANKS {
        starts.push((format!("ft-dmdc-{r}"), with(d.rank(r)), true));
    }
    for c in SCALES {
        starts.push((format!("ft-thr-{c}"), scaled(&m, c), false));
    }
    let mut jobs = Vec::new();
    for (config, mut x, freeze) in starts.into_iter().filter(|s| todo(&s.0)) {
        let t0 = Instant::now();
        let frozen = x.wrec.clone();
        let mut tr = Trainer::new(&x, 64, 64, threads);
        tr.freeze_wrec = freeze;
        let (bpc, rate) = tr.epoch(&mut x, &chars[..TRAIN_END], FT_LR);
        assert!(!freeze || x.wrec == frozen, "the frozen recurrent matrix moved in {name} {config}");
        eprintln!("[{name}] {config}: fine-tune train {bpc:.4} rate {rate:.4} | {:.0} s", t0.elapsed().as_secs_f64());
        jobs.push((config, x));
        if jobs.len() == threads {
            score_all(&name, std::mem::take(&mut jobs), chars, threads);
        }
    }
    score_all(&name, jobs, chars, threads);
    eprintln!("[{name}] DONE");
}

/// One arm E training run, as the sweep binaries (12 threads).
fn train(name: &str, n: usize, seed: u64, epochs: usize, chars: &[u8]) -> (f64, f64) {
    if let Some(r) = rows(LONG).into_iter().find(|r| r[0] == name) {
        eprintln!("[{name}] already done, skipping");
        return (r[3].parse().unwrap(), r[4].parse().unwrap());
    }
    let t0 = Instant::now();
    let (mut m, rate0) =
        calibrated_opts(cfg(n, seed), Spectrum::Shared8, true, &opts(), &chars[..20_000], 1000, 0.1).expect("build");
    let g1 = eval_crate(&m, chars, 0, &[1..50_000]).expect("eval")[0].bpc;
    assert!((g1 - (V as f64).log2()).abs() < 1e-9, "GATE G1 FAILED for {name}: {g1}");
    eprintln!("[{name}] N {n} g_in {:.4} initial rate {rate0:.4}; G1 {g1:.4} PASS", m.cfg.g_in);
    let mut tr = Trainer::new(&m, 64, 64, 12);
    let mut curve: Vec<f64> = Vec::new();
    for e in 0..epochs {
        let lr = lr_at(e, epochs, 0.01) as f64;
        let (bpc, rate) = tr.epoch(&mut m, &chars[..TRAIN_END], lr);
        let v = eval_crate(&m, chars, 8_900_000, &[TRAIN_END..VALID_END]).expect("eval")[0];
        eprintln!(
            "[{name}] epoch {:2} lr {lr:.5} train {bpc:.4} rate {rate:.4} | monitor valid {:.4} | {:.0} s",
            e + 1, v.bpc, t0.elapsed().as_secs_f64()
        );
        curve.push(v.bpc);
    }
    assert!(mirror_matches_crate(&m, &chars[..20_000]).expect("gate"), "GATE G2 FAILED for {name}");
    let (c, mi) = (
        eval_crate(&m, chars, 9_400_000, &[VALID_END..SUBSET]).expect("eval")[0],
        eval_mirror(&m, chars, 9_400_000, &[VALID_END..SUBSET])[0],
    );
    assert!((c.bpc - mi.bpc).abs() < 1e-12, "GATE G2a FAILED for {name}");
    let sc = eval_crate(&m, chars, 0, &[TRAIN_END..VALID_END, VALID_END..SUBSET]).expect("eval");
    eprintln!(
        "[{name}] FINAL valid {:.5} test {:.5} (SE {:.4}) rate {:.4} | G2 PASS, G2a PASS | {:.0} s",
        sc[0].bpc, sc[1].bpc, sc[1].se, sc[1].rate, t0.elapsed().as_secs_f64()
    );
    append(
        LONG,
        &format!(
            "{name}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            m.n_params() + m.taus_m.len(), m.cfg.g_in, sc[0].bpc, sc[1].bpc, sc[1].se, sc[1].rate,
            curve[epochs - 2] - curve[epochs - 1],
            curve.iter().map(|x| format!("{x:.4}")).collect::<Vec<_>>().join(",")
        ),
    );
    (sc[0].bpc, sc[1].bpc)
}

// ---------------------------------------------------------------- report

fn gru_ledger(h: usize) -> f64 {
    let h = h as f64;
    (4.5 * (3.0 * h * h + 30.0 * h) + 0.9 * 3.0 * h) / 1000.0
}

/// Ledger nJ per character. `rank`: the recurrent layer is factorized.
/// `dense_readout`: the registered ledger (27N MACs); otherwise 27 additions per spike.
fn snn_ledger(n: usize, rate: f64, rank: Option<usize>, dense_readout: bool) -> f64 {
    let (nf, sbar) = (n as f64, rate * n as f64);
    let (mut macs, mut adds) = (5.0 * nf, nf);
    if dense_readout { macs += 27.0 * nf } else { adds += 27.0 * sbar }
    match rank {
        Some(r) => {
            macs += nf * r as f64;
            adds += sbar * r as f64;
        }
        None => adds += sbar * nf,
    }
    (4.5 * macs + 0.9 * adds) / 1000.0
}

/// (mean test BPC, ledger nJ) of the 20-epoch GRUs at their chosen rate.
fn gru_curve() -> Vec<(f64, f64)> {
    let rs = rows("results/gru20.tsv");
    [32usize, 64, 128, 292]
        .iter()
        .map(|&h| {
            let of = |r: &&Vec<String>| r[0].parse::<usize>().unwrap() == h;
            let best = rs.iter().filter(of).filter(|r| r[2] == "0").min_by(|a, b| a[4].parse::<f64>().unwrap().total_cmp(&b[4].parse().unwrap())).unwrap()[1].clone();
            let t: Vec<f64> = rs.iter().filter(of).filter(|r| r[1] == best).map(|r| r[5].parse().unwrap()).collect();
            assert_eq!(t.len(), 3);
            (t.iter().sum::<f64>() / 3.0, gru_ledger(h))
        })
        .collect()
}

fn gru_energy_at(pts: &[(f64, f64)], bpc: f64) -> Option<f64> {
    let mut p = pts.to_vec();
    p.sort_by(|a, b| a.0.total_cmp(&b.0));
    p.windows(2).find(|w| bpc >= w[0].0 && bpc <= w[1].0).map(|w| {
        let f = (bpc - w[0].0) / (w[1].0 - w[0].0);
        (w[0].1.ln() + f * (w[1].1.ln() - w[0].1.ln())).exp()
    })
}

struct Cell {
    valid: f64,
    test: Vec<f64>,
    rate: Vec<f64>,
}
impl Cell {
    fn mt(&self) -> f64 {
        self.test.iter().sum::<f64>() / 3.0
    }
    fn mr(&self) -> f64 {
        self.rate.iter().sum::<f64>() / 3.0
    }
    fn range(&self) -> f64 {
        self.test.iter().cloned().fold(f64::MIN, f64::max) - self.test.iter().cloned().fold(f64::MAX, f64::min)
    }
}

fn rank_of(config: &str) -> Option<usize> {
    let c = config.trim_start_matches("ft-");
    c.strip_prefix("dmdc-").or(c.strip_prefix("svd-")).map(|r| r.parse().unwrap())
}

fn report() {
    let all = rows(TSV);
    let gru = gru_curve();
    let f3 = |x: Option<f64>| x.map(|v| format!("{v:.3}")).unwrap_or("—".into());
    println!("# Rung 6: reduced-order inference, and the 40-epoch check\n");
    let mut configs: Vec<String> = vec!["ref".into()];
    configs.extend(RANKS.iter().map(|r| format!("dmdc-{r}")));
    configs.extend(RANKS.iter().map(|r| format!("svd-{r}")));
    configs.extend(SCALES.iter().map(|c| format!("thr-{c}")));
    configs.push("ft-control".into());
    configs.extend(FT_RANKS.iter().map(|r| format!("ft-dmdc-{r}")));
    configs.extend(SCALES.iter().map(|c| format!("ft-thr-{c}")));
    let mut dmdc_wins = Vec::new();
    let mut thr_wins = Vec::new();
    let mut complete = true;
    for n in [512usize, 1024] {
        let cell = |config: &str| -> Option<Cell> {
            let rs: Vec<&Vec<String>> =
                (0..3).filter_map(|s| all.iter().find(|r| r[0] == format!("E{n}x20-s{s}") && r[1] == config)).collect();
            (rs.len() == 3).then(|| Cell {
                valid: rs.iter().map(|r| r[2].parse::<f64>().unwrap()).sum::<f64>() / 3.0,
                test: rs.iter().map(|r| r[3].parse().unwrap()).collect(),
                rate: rs.iter().map(|r| r[5].parse().unwrap()).collect(),
            })
        };
        let ratio = |bpc: f64, rate: f64, rank: Option<usize>, dense: bool| {
            gru_energy_at(&gru, bpc).map(|g| snn_ledger(n, rate, rank, dense) / g)
        };
        println!("## N = {n}\n\n| configuration | mean valid | mean test | loss against comparator | spike rate | ledger nJ | mean ratio | lower in every seed | wins | spike-driven-readout nJ | its ratio |\n|---|---|---|---|---|---|---|---|---|---|---|");
        for config in &configs {
            let Some(c) = cell(config) else {
                complete = false;
                continue;
            };
            let ft = config.starts_with("ft-");
            let comp = cell(if ft { "ft-control" } else { "ref" });
            let rank = rank_of(config);
            let (r, rs) = (ratio(c.mt(), c.mr(), rank, true), ratio(c.mt(), c.mr(), rank, false));
            let is_comp = config == "ref" || config == "ft-control";
            let (mut every, mut wins, mut loss) = (String::from("—"), String::from("—"), String::from("—"));
            if let (false, Some(k)) = (is_comp, &comp) {
                loss = format!("{:+.4}", c.mt() - k.mt());
                let kr = ratio(k.mt(), k.mr(), None, true);
                let each = (0..3).all(|s| {
                    match (ratio(c.test[s], c.rate[s], rank, true), ratio(k.test[s], k.rate[s], None, true)) {
                        (Some(a), Some(b)) => a < b,
                        _ => false,
                    }
                });
                let w = matches!((r, kr), (Some(a), Some(b)) if b - a > 0.02) && each;
                every = if each { "yes" } else { "no" }.into();
                wins = if w { "**yes**" } else { "no" }.into();
                if w && config.contains("dmdc") { dmdc_wins.push(format!("{config} at N = {n}")) }
                if w && config.contains("thr") { thr_wins.push(format!("{config} at N = {n}")) }
            }
            println!(
                "| {config} | {:.4} | {:.4} | {loss} | {:.4} | {:.1} | {} | {every} | {wins} | {:.1} | {} |",
                c.valid, c.mt(), c.mr(), snn_ledger(n, c.mr(), rank, true), f3(r), snn_ledger(n, c.mr(), rank, false), f3(rs)
            );
        }
        println!("\n### What the data supplied, N = {n} (not fine-tuned)\n\n| rank | DMDc test | SVD test | DMDc better by | larger seed range | better by the rule | drive energy in r modes | SVD energy in r |\n|---|---|---|---|---|---|---|---|");
        let spec = rows(SPECTRA);
        let share = |col: usize, k: usize| -> String {
            let v: Vec<f64> = (0..3)
                .filter_map(|s| spec.iter().find(|r| r[0] == format!("E{n}x20-s{s}")))
                .map(|r| r[col].split(',').nth(k).unwrap().parse::<f64>().unwrap())
                .collect();
            if v.is_empty() { "—".into() } else { format!("{:.3}", v.iter().sum::<f64>() / v.len() as f64) }
        };
        for (k, r) in RANKS.iter().enumerate() {
            if let (Some(d), Some(s)) = (cell(&format!("dmdc-{r}")), cell(&format!("svd-{r}"))) {
                let (diff, band) = (s.mt() - d.mt(), d.range().max(s.range()));
                println!(
                    "| {r} | {:.4} | {:.4} | {diff:+.4} | {band:.4} | {} | {} | {} |",
                    d.mt(), s.mt(), if diff > 0.01 && diff > band { "yes" } else { "no" }, share(1, k), share(2, k)
                );
            }
        }
        println!();
    }
    if complete {
        println!("## The rung's test\n");
        println!(
            "DMDc configurations that win: {}.\n\nRung 6 {}.\n\nThreshold configurations that win (the spike-rate axis): {}.\n",
            if dmdc_wins.is_empty() { "none".into() } else { dmdc_wins.join(", ") },
            if dmdc_wins.is_empty() { "does NOT pass" } else { "PASSES" },
            if thr_wins.is_empty() { "none".into() } else { thr_wins.join(", ") }
        );
    } else {
        println!("Part A is not complete.\n");
    }

    println!("## Part B — 40 epochs\n");
    let long = rows(LONG);
    let s20 = rows("results/sweep20-arms.tsv").into_iter().find(|r| r[0] == "E512x20-s0");
    let s40 = long.iter().find(|r| r[0] == "E512x40-s0");
    let pick = |p: &str| rows(p).into_iter().find(|r| r[0] == "128" && r[1] == "0.003" && r[2] == "0");
    let (g20, g40) = (pick("results/gru20.tsv"), pick("results/gru40.tsv"));
    if let Some(c) = long.iter().find(|r| r[0] == "E128-check-s0") {
        let (v, t): (f64, f64) = (c[3].parse().unwrap(), c[4].parse().unwrap());
        println!("G0 (E seed 0 at N = 128, 10 epochs): valid {v:.5} test {t:.5}  {}\n", if (v - G0_VALID).abs() < 5e-5 && (t - G0_TEST).abs() < 5e-5 { "PASS" } else { "FAIL" });
    }
    println!("| model | epochs | valid | test | last-epoch gain |\n|---|---|---|---|---|");
    let p = |r: &Vec<String>, i: usize| r[i].parse::<f64>().unwrap();
    let gain_of = |curve: &str| {
        let c: Vec<f64> = curve.split(',').map(|x| x.parse().unwrap()).collect();
        c[c.len() - 2] - c[c.len() - 1]
    };
    let mut gains = Vec::new();
    if let (Some(a), Some(b)) = (&s20, s40) {
        println!("| SNN, 512 neurons, seed 0 | 20 | {:.4} | {:.4} | {:.4} |", p(a, 3), p(a, 4), p(a, 7));
        println!("| SNN, 512 neurons, seed 0 | 40 | {:.4} | {:.4} | {:.4} |", p(b, 3), p(b, 4), p(b, 7));
        gains.push(("SNN", p(a, 4) - p(b, 4)));
    }
    if let (Some(a), Some(b)) = (&g20, &g40) {
        println!("| GRU-128, seed 0 | 20 | {:.4} | {:.4} | {:.4} |", p(a, 4), p(a, 5), gain_of(&a[7]));
        println!("| GRU-128, seed 0 | 40 | {:.4} | {:.4} | {:.4} |", p(b, 4), p(b, 5), gain_of(&b[7]));
        gains.push(("GRU", p(a, 5) - p(b, 5)));
    }
    println!();
    for (who, g) in &gains {
        println!("{who}: 40 epochs lower by {g:+.4} (threshold 0.01): {}.", if *g > 0.01 { "still under-trained at 20 epochs by the rule" } else { "not under-trained at 20 epochs by the rule" });
    }
    if gains.len() == 2 {
        println!("\nSNN gain minus GRU gain: {:+.4}.", gains[0].1 - gains[1].1);
    } else {
        println!("\nPart B is not complete.");
    }
}

fn main() {
    let usage = "usage: rung6 <text8 path> <compress N seed threads|long40|report>";
    let arg = |k: usize| std::env::args().nth(k).expect(usage);
    let mode = arg(2);
    if mode == "report" {
        return report();
    }
    let chars = load_subset(std::path::Path::new(&arg(1))).expect("corpus");
    match mode.as_str() {
        "compress" => compress(arg(3).parse().unwrap(), arg(4).parse().unwrap(), arg(5).parse().unwrap(), &chars),
        "long40" => {
            let (v, t) = train("E128-check-s0", 128, 0, 10, &chars);
            assert!((v - G0_VALID).abs() < 5e-5 && (t - G0_TEST).abs() < 5e-5, "GATE G0 FAILED: valid {v} test {t}");
            eprintln!("G0 PASS: valid {v:.5} test {t:.5}");
            train("E512x40-s0", 512, 0, 40, &chars);
        }
        m => panic!("unknown mode {m}"),
    }
}
