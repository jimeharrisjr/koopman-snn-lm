//! A trainable one-layer recurrent Koopman SNN language model.
//!
//! State step (per neuron j, drive d = W_in·x_t + W_rec·s_{t−1}):
//!
//! ```text
//! v' = α v + γ i + δ d        i' = β i + (1 − β) d
//! s  = [v' ≥ θ]               v  = v' − θ s
//! logits_t = b + R·s_t  (+ additive window over the last K characters)
//! ```
//!
//! α, β, γ, δ are the closed-form propagator entries, read out of a
//! `kdmd_snn::KoopmanLayer::lif_hetero` layer — never recomputed here.
//!
//! **Two forward paths.** Training uses the in-repo mirror below (truncated
//! BPTT with a per-character loss, which the crate's whole-sequence
//! `Trainer` does not offer). Every reported number comes from
//! [`Model::to_network`] stepped by the crate itself. The mirror reproduces
//! the crate's arithmetic in the same order, and `mirror_matches_crate`
//! (test and run-time gate) checks the two give identical spikes.

use crate::corpus::V;
use crate::encoding::Encoding;
use crate::reservoir::{Rng, TAU_M_HI, TAU_M_LO, TAU_S};
use faer::Mat;
use crate::spectrum::{legendre_block, legendre_window, res_entries, res_entry_grads, resonator_params, LEG_D};
use kdmd_snn::neuron::lif_entry_grads;
use kdmd_snn::{KoopmanLayer, Network, Operator, SnnError, SpikeVec};

#[derive(Debug, Clone, Copy)]
pub struct ModelCfg {
    pub n: usize,
    pub enc: Encoding,
    /// Initial recurrent scale: W_rec = rho0 · G / sqrt(n). 0 = no recurrence
    /// (and none is trained).
    pub rho0: f64,
    /// Input scale: W_in = g_in · G / sqrt(mean active lines per character).
    pub g_in: f64,
    /// Additive window lags on the readout (0 = spikes only).
    pub k: usize,
    pub seed: u64,
}

/// The layer's linear operator (rung 4's arms). Rung 3 is `LogSpaced`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Spectrum {
    /// LIF blocks, τ_m log-spaced 1–64 characters (rung 3).
    LogSpaced,
    /// LIF blocks, τ_m = 8 characters for every neuron.
    Shared8,
    /// Damped rotation per neuron.
    Resonator,
    /// Block-diagonal Legendre memory operator, one state per neuron.
    Legendre,
}

impl Spectrum {
    pub fn is_lif(&self) -> bool {
        matches!(self, Spectrum::LogSpaced | Spectrum::Shared8)
    }
}

/// Bounds on a trained membrane time constant (τ_s = 0.5 stays separated).
pub const TAU_TRAIN_LO: f64 = 0.6;
pub const TAU_TRAIN_HI: f64 = 512.0;
/// Lower bound on a trained resonator decay time (no second time constant
/// to stay clear of).
pub const RES_TAU_LO: f64 = 0.1;

/// Departures from a spectrum's registered construction (rung 4 controls).
#[derive(Clone, Debug)]
pub struct Opts {
    /// Synaptic time constant of the LIF spectra.
    pub tau_s: f64,
    /// Lower clamp on a trained LIF membrane time constant.
    pub tau_lo: f64,
    /// Membrane time constants to use in place of the spectrum's own (LIF).
    pub taus: Option<Vec<f64>>,
    /// Resonator with every angle zero: a leaky integrator, no rotation.
    pub zero_omega: bool,
    /// Rung 5: a trained membrane time constant per character and neuron
    /// (LIF spectra with `train_tau`).
    pub token_tau: bool,
}
impl Default for Opts {
    fn default() -> Self {
        Opts { tau_s: TAU_S, tau_lo: TAU_TRAIN_LO, taus: None, zero_omega: false, token_tau: false }
    }
}

#[derive(Clone)]
pub struct Model {
    pub cfg: ModelCfg,
    pub spec: Spectrum,
    /// Train `log τ_m` per neuron (LIF spectra only).
    pub train_tau: bool,
    pub d_in: usize,
    pub codes: Vec<Vec<u32>>,
    /// Column-major: win[j_in * n + i].
    pub win: Vec<f64>,
    /// Column-major: wrec[j * n + i]; empty if rho0 == 0.
    pub wrec: Vec<f64>,
    /// r[j * V + c].
    pub r: Vec<f64>,
    pub b: Vec<f64>,
    /// ww[(lag * V + ch) * V + c]; empty if k == 0.
    pub ww: Vec<f64>,
    /// Per-neuron 2×2 block `[a00 a01; a10 a11]` and coupling `(c0, c1)`
    /// (every spectrum but Legendre).
    pub a00: Vec<f64>,
    pub a01: Vec<f64>,
    pub a10: Vec<f64>,
    pub a11: Vec<f64>,
    pub c0: Vec<f64>,
    pub c1: Vec<f64>,
    /// Membrane time constants (LIF spectra) and their logs (the trained
    /// parameter when `train_tau`).
    pub taus_m: Vec<f64>,
    pub ltau: Vec<f64>,
    /// Resonator angles (trained with `log τ` when `train_tau`).
    pub omega: Vec<f64>,
    /// Synaptic time constant and lower τ_m clamp (LIF spectra).
    pub tau_s: f64,
    pub tau_lo: f64,
    /// Legendre blocks, row-major: leg[(g·D + p)·D + q].
    pub leg: Vec<f64>,
    pub theta: f64,
    /// Rung 5, token-dependent decay: `log τ_m` per character and neuron,
    /// ltok[u·n + j]; empty unless enabled. The block entries per character
    /// follow in the same layout (a10 is zero for LIF).
    pub ltok: Vec<f64>,
    /// The time constants themselves, exp(ltok), kept as arm E keeps `taus_m`.
    pub ttok: Vec<f64>,
    pub ta00: Vec<f64>,
    pub ta01: Vec<f64>,
    pub ta11: Vec<f64>,
    pub tc0: Vec<f64>,
    pub tc1: Vec<f64>,
}

fn taus_for(spec: Spectrum, n: usize) -> Vec<f64> {
    match spec {
        Spectrum::Shared8 => vec![8.0; n],
        _ => (0..n)
            .map(|i| TAU_M_LO * (TAU_M_HI / TAU_M_LO).powf(i as f64 / (n - 1) as f64))
            .collect(),
    }
}

impl Model {
    /// Rung 3's model: log-spaced LIF, fixed time constants.
    pub fn new(cfg: ModelCfg) -> Result<Self, SnnError> {
        Self::with_spectrum(cfg, Spectrum::LogSpaced, false)
    }

    pub fn with_spectrum(cfg: ModelCfg, spec: Spectrum, train_tau: bool) -> Result<Self, SnnError> {
        Self::with_opts(cfg, spec, train_tau, &Opts::default())
    }

    pub fn with_opts(cfg: ModelCfg, spec: Spectrum, train_tau: bool, opts: &Opts) -> Result<Self, SnnError> {
        let n = cfg.n;
        assert!(opts.taus.is_none() || spec.is_lif(), "custom time constants are for LIF spectra");
        assert!(!opts.zero_omega || (spec == Spectrum::Resonator && !train_tau));
        assert!(!train_tau || spec != Spectrum::Legendre, "Legendre blocks are not trained");
        let codes = cfg.enc.codes();
        let d_in = cfg.enc.d_in();
        let mean_active = codes.iter().map(|c| c.len()).sum::<usize>() as f64 / V as f64;
        let mut rng = Rng::new(cfg.seed);
        let s_in = cfg.g_in / mean_active.sqrt();
        let mut win: Vec<f64> = (0..n * d_in).map(|_| s_in * rng.normal()).collect();
        let wrec: Vec<f64> = if cfg.rho0 != 0.0 {
            let s = cfg.rho0 / (n as f64).sqrt();
            (0..n * n).map(|_| s * rng.normal()).collect()
        } else {
            Vec::new()
        };
        let mut m = Model {
            cfg,
            spec,
            train_tau,
            d_in,
            codes,
            win: Vec::new(),
            wrec,
            r: vec![0.0; n * V],
            b: vec![0.0; V],
            ww: vec![0.0; cfg.k * V * V],
            a00: Vec::new(),
            a01: Vec::new(),
            a10: Vec::new(),
            a11: Vec::new(),
            c0: Vec::new(),
            c1: Vec::new(),
            taus_m: Vec::new(),
            ltau: Vec::new(),
            omega: Vec::new(),
            tau_s: opts.tau_s,
            tau_lo: opts.tau_lo,
            leg: Vec::new(),
            theta: 1.0,
            ltok: Vec::new(),
            ttok: Vec::new(),
            ta00: Vec::new(),
            ta01: Vec::new(),
            ta11: Vec::new(),
            tc0: Vec::new(),
            tc1: Vec::new(),
        };
        match spec {
            Spectrum::LogSpaced | Spectrum::Shared8 => {
                m.taus_m = match &opts.taus {
                    Some(t) => {
                        assert_eq!(t.len(), n);
                        t.clone()
                    }
                    None => taus_for(spec, n),
                };
                m.ltau = m.taus_m.iter().map(|t| t.ln()).collect();
                m.refresh_lif()?;
            }
            Spectrum::Resonator => {
                let (rho, mut omega) = resonator_params(n);
                if opts.zero_omega {
                    omega.fill(0.0);
                }
                m.a00 = (0..n).map(|j| rho[j] * omega[j].cos()).collect();
                m.a01 = (0..n).map(|j| -rho[j] * omega[j].sin()).collect();
                m.a10 = (0..n).map(|j| rho[j] * omega[j].sin()).collect();
                m.a11 = (0..n).map(|j| rho[j] * omega[j].cos()).collect();
                m.c0 = (0..n).map(|j| 1.0 - rho[j]).collect();
                m.c1 = vec![0.0; n];
                m.taus_m = taus_for(spec, n);
                m.ltau = m.taus_m.iter().map(|t| t.ln()).collect();
                m.omega = omega;
            }
            Spectrum::Legendre => {
                let d = LEG_D;
                assert!(n % d == 0, "Legendre needs n divisible by {d}");
                let groups = n / d;
                for g in 0..groups {
                    let (abar, bbar) = legendre_block(d, legendre_window(g, groups));
                    m.leg.extend_from_slice(&abar);
                    // Each group starts as a true Legendre memory of one
                    // scalar signal: column c of the group is b̂ · G[8g, c].
                    let rms = (bbar.iter().map(|x| x * x).sum::<f64>() / d as f64).sqrt();
                    for c in 0..d_in {
                        let base = win[c * n + g * d];
                        for q in 0..d {
                            win[c * n + g * d + q] = bbar[q] / rms * base;
                        }
                    }
                }
            }
        }
        m.win = win;
        if opts.token_tau {
            assert!(train_tau && spec.is_lif(), "token-dependent decay needs a trained LIF spectrum");
            m.ltok = (0..V).flat_map(|_| m.ltau.clone()).collect();
            m.ttok = (0..V).flat_map(|_| m.taus_m.clone()).collect();
            m.refresh_tok()?;
        }
        Ok(m)
    }

    /// Block entries `(a00, a01, a11, c0, c1)` in force when `ch` is read.
    #[inline]
    pub fn entries(&self, ch: u8) -> (&[f64], &[f64], &[f64], &[f64], &[f64]) {
        if self.ltok.is_empty() {
            (&self.a00, &self.a01, &self.a11, &self.c0, &self.c1)
        } else {
            let n = self.cfg.n;
            let r = ch as usize * n..(ch as usize + 1) * n;
            (&self.ta00[r.clone()], &self.ta01[r.clone()], &self.ta11[r.clone()], &self.tc0[r.clone()], &self.tc1[r])
        }
    }

    /// Token-dependent decay enabled (rung 5).
    pub fn tok(&self) -> bool {
        !self.ltok.is_empty()
    }

    /// Membrane time constants used when character `u` is read.
    pub fn taus_for_token(&self, u: usize) -> Vec<f64> {
        let n = self.cfg.n;
        self.ttok[u * n..(u + 1) * n].to_vec()
    }

    /// Rebuild the per-character LIF propagator entries from `ltok` through
    /// the crate's closed-form construction, one probe layer per character.
    pub fn refresh_tok(&mut self) -> Result<(), SnnError> {
        let n = self.cfg.n;
        for v in [&mut self.ta00, &mut self.ta01, &mut self.ta11, &mut self.tc0, &mut self.tc1] {
            v.resize(V * n, 0.0);
        }
        for u in 0..V {
            let taus = self.taus_for_token(u);
            let probe = KoopmanLayer::lif_hetero(&taus, &vec![self.tau_s; n], 1.0, 1.0, 1.0, Mat::zeros(n, 1), 1)?;
            match probe.operator() {
                Operator::PerNeuron { blocks, .. } => {
                    for j in 0..n {
                        self.ta00[u * n + j] = blocks[(0, j)];
                        self.ta01[u * n + j] = blocks[(1, j)];
                        assert!(blocks[(2, j)] == 0.0);
                        self.ta11[u * n + j] = blocks[(3, j)];
                    }
                }
                _ => unreachable!("lif_hetero builds a PerNeuron operator"),
            }
            for j in 0..n {
                self.tc0[u * n + j] = probe.coupling(0, j);
                self.tc1[u * n + j] = probe.coupling(1, j);
            }
            assert_eq!(probe.jumps(), &[-probe.theta(), 0.0]);
            assert!(probe.theta() == self.theta);
        }
        Ok(())
    }

    /// Rebuild the LIF propagator entries from `taus_m` through the crate's
    /// closed-form construction (never recomputed here).
    pub fn refresh_lif(&mut self) -> Result<(), SnnError> {
        let n = self.cfg.n;
        let probe =
            KoopmanLayer::lif_hetero(&self.taus_m, &vec![self.tau_s; n], 1.0, 1.0, 1.0, Mat::zeros(n, 1), 1)?;
        match probe.operator() {
            Operator::PerNeuron { blocks, .. } => {
                self.a00 = (0..n).map(|j| blocks[(0, j)]).collect();
                self.a01 = (0..n).map(|j| blocks[(1, j)]).collect();
                self.a10 = (0..n).map(|j| blocks[(2, j)]).collect();
                self.a11 = (0..n).map(|j| blocks[(3, j)]).collect();
            }
            _ => unreachable!("lif_hetero builds a PerNeuron operator"),
        }
        assert!(self.a10.iter().all(|&x| x == 0.0));
        self.c0 = (0..n).map(|j| probe.coupling(0, j)).collect();
        self.c1 = (0..n).map(|j| probe.coupling(1, j)).collect();
        assert_eq!(probe.jumps(), &[-probe.theta(), 0.0]);
        self.theta = probe.theta();
        Ok(())
    }

    /// Rebuild the resonator blocks from `taus_m` and `omega`.
    pub fn refresh_res(&mut self) {
        for j in 0..self.cfg.n {
            let e = res_entries(self.taus_m[j], self.omega[j]);
            self.a00[j] = e[0];
            self.a11[j] = e[1];
            self.a01[j] = e[2];
            self.c0[j] = e[3];
            self.c1[j] = e[4];
            self.a10[j] = e[5];
        }
    }

    pub fn n_params(&self) -> usize {
        self.win.len() + self.wrec.len() + self.r.len() + self.b.len() + self.ww.len()
    }

    /// The same network as a `kdmd_snn::Network` (batch 1).
    pub fn to_network(&self) -> Result<Network, SnnError> {
        let n = self.cfg.n;
        let w_in = Mat::from_fn(n, self.d_in, |i, j| self.win[j * n + i]);
        let mut layer = match self.spec {
            Spectrum::LogSpaced | Spectrum::Shared8 => {
                KoopmanLayer::lif_hetero(&self.taus_m, &vec![self.tau_s; n], 1.0, 1.0, 1.0, w_in, 1)?
            }
            Spectrum::Resonator => {
                let mut blocks = Mat::<f64>::zeros(4, n);
                let mut coupling = Mat::<f64>::zeros(2, n);
                for j in 0..n {
                    blocks[(0, j)] = self.a00[j];
                    blocks[(1, j)] = self.a01[j];
                    blocks[(2, j)] = self.a10[j];
                    blocks[(3, j)] = self.a11[j];
                    coupling[(0, j)] = self.c0[j];
                    coupling[(1, j)] = self.c1[j];
                }
                let op = Operator::PerNeuron { blocks, n_state_vars: 2 };
                KoopmanLayer::new(op, w_in, vec![0.0; 2], self.theta, 1)?.with_coupling(coupling)?
            }
            Spectrum::Legendre => {
                let d = LEG_D;
                let mut a = Mat::<f64>::zeros(n, n);
                for g in 0..n / d {
                    for p in 0..d {
                        for q in 0..d {
                            a[(g * d + p, g * d + q)] = self.leg[(g * d + p) * d + q];
                        }
                    }
                }
                KoopmanLayer::new(Operator::Dense(a), w_in, vec![1.0], self.theta, 1)?
            }
        };
        if !self.wrec.is_empty() {
            layer = layer.with_recurrent(Mat::from_fn(n, n, |i, j| self.wrec[j * n + i]))?;
        }
        Network::new(vec![layer], 1)
    }

    /// Logits for the character after position `t`, given the spikes at `t`.
    pub fn logits(&self, spikes: &[u32], chars: &[u8], t: usize, out: &mut [f64; V]) {
        out.copy_from_slice(&self.b);
        for &j in spikes {
            let row = &self.r[j as usize * V..j as usize * V + V];
            for c in 0..V {
                out[c] += row[c];
            }
        }
        for lag in 0..self.cfg.k.min(t + 1) {
            let o = (lag * V + chars[t - lag] as usize) * V;
            for c in 0..V {
                out[c] += self.ww[o + c];
            }
        }
    }
}

/// Softmax in place; returns −log2 p(target).
pub fn softmax_bits64(l: &mut [f64; V], target: usize) -> f64 {
    let mx = l.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let mut z = 0.0;
    for x in l.iter_mut() {
        *x = (*x - mx).exp();
        z += *x;
    }
    for x in l.iter_mut() {
        *x /= z;
    }
    -l[target].max(1e-300).log2()
}

/// Per-stream recurrent state carried across truncation windows.
#[derive(Clone)]
pub struct StreamState {
    pub v: Vec<f64>,
    pub i: Vec<f64>,
    pub prev: Vec<u32>,
}
impl StreamState {
    pub fn zeros(n: usize) -> Self {
        StreamState { v: vec![0.0; n], i: vec![0.0; n], prev: Vec::new() }
    }
}

/// One mirror step. Writes the pre-reset potentials into `vpre` and the
/// spikes into `out` (ascending). Arithmetic order matches the crate.
#[inline]
pub fn mirror_step(
    m: &Model,
    st: &mut StreamState,
    ch: u8,
    drive: &mut [f64],
    vpre: &mut [f64],
    out: &mut Vec<u32>,
) {
    let n = m.cfg.n;
    drive.fill(0.0);
    for &j in &m.codes[ch as usize] {
        let col = &m.win[j as usize * n..(j as usize + 1) * n];
        for i in 0..n {
            drive[i] += col[i];
        }
    }
    if !m.wrec.is_empty() {
        for &j in &st.prev {
            let col = &m.wrec[j as usize * n..(j as usize + 1) * n];
            for i in 0..n {
                drive[i] += col[i];
            }
        }
    }
    out.clear();
    if m.spec == Spectrum::Legendre {
        // One state per neuron; each block summed in ascending column order
        // (the crate's dense product adds exact zeros around it).
        let d = LEG_D;
        for g in 0..n / d {
            let a = &m.leg[g * d * d..(g + 1) * d * d];
            let x = &st.v[g * d..(g + 1) * d];
            for p in 0..d {
                let mut acc = 0.0;
                for q in 0..d {
                    acc += a[p * d + q] * x[q];
                }
                let mut y = 0.0;
                y += acc;
                y += 1.0 * drive[g * d + p];
                vpre[g * d + p] = y;
            }
        }
        for j in 0..n {
            let mut y = vpre[j];
            if y >= m.theta {
                y += -m.theta;
                out.push(j as u32);
            }
            st.v[j] = y;
        }
    } else {
        let (a00, a01, a11, c0, c1) = m.entries(ch);
        for j in 0..n {
            let mut y0 = 0.0;
            y0 += a00[j] * st.v[j];
            y0 += a01[j] * st.i[j];
            y0 += c0[j] * drive[j];
            let mut y1 = 0.0;
            y1 += m.a10[j] * st.v[j];
            y1 += a11[j] * st.i[j];
            y1 += c1[j] * drive[j];
            vpre[j] = y0;
            if y0 >= m.theta {
                y0 += -m.theta;
                out.push(j as u32);
            }
            st.v[j] = y0;
            st.i[j] = y1;
        }
    }
    st.prev.clear();
    st.prev.extend_from_slice(out);
}

/// Gradient accumulator (same layouts as the model).
pub struct Grads {
    pub win: Vec<f64>,
    pub wrec: Vec<f64>,
    pub r: Vec<f64>,
    pub b: Vec<f64>,
    pub ww: Vec<f64>,
    /// Propagator-entry gradients, ent[k·n + j] with k over [α, β, γ, δ, 1−β]
    /// (the crate's `lif_entry_grads` order) and then the lower-left block
    /// entry a10; empty unless the operator is trained.
    pub ent: Vec<f64>,
    pub bits: f64,
    pub spikes: u64,
}
impl Grads {
    pub fn zeros(m: &Model) -> Self {
        Grads {
            win: vec![0.0; m.win.len()],
            wrec: vec![0.0; m.wrec.len()],
            r: vec![0.0; m.r.len()],
            b: vec![0.0; V],
            ww: vec![0.0; m.ww.len()],
            ent: vec![0.0; if m.tok() { 6 * m.cfg.n * V } else if m.train_tau { 6 * m.cfg.n } else { 0 }],
            bits: 0.0,
            spikes: 0,
        }
    }
    fn clear(&mut self) {
        for v in [&mut self.win, &mut self.wrec, &mut self.r, &mut self.b, &mut self.ww, &mut self.ent] {
            v.fill(0.0);
        }
        self.bits = 0.0;
        self.spikes = 0;
    }
    fn add(&mut self, o: &Grads) {
        for (a, b) in [
            (&mut self.win, &o.win),
            (&mut self.wrec, &o.wrec),
            (&mut self.r, &o.r),
            (&mut self.b, &o.b),
            (&mut self.ww, &o.ww),
            (&mut self.ent, &o.ent),
        ] {
            for (x, y) in a.iter_mut().zip(b) {
                *x += *y;
            }
        }
        self.bits += o.bits;
        self.spikes += o.spikes;
    }
}

/// Fast-sigmoid surrogate derivative, 1 / (1 + β|x|)² (the crate's default).
pub const SURROGATE_BETA: f64 = 5.0;

struct Scratch {
    drive: Vec<f64>,
    vpre: Vec<f64>,       // t_len × n
    spikes: Vec<Vec<u32>>, // t_len
    dlog: Vec<[f64; V]>,
    lam_v: Vec<f64>,
    lam_i: Vec<f64>,
    dldd: Vec<f64>,
    gs: Vec<f64>,
    // Stored only when τ is trained: state before each step, and the drive.
    pv: Vec<f64>,
    pi: Vec<f64>,
    drv: Vec<f64>,
}

/// Forward and backward over one truncation window of one stream:
/// characters `chars[pos..pos + t_len]`, targets `chars[pos + 1..=pos + t_len]`.
/// Gradients are of the mean loss in nats over `denom` predictions.
fn window_pass(
    m: &Model,
    chars: &[u8],
    pos: usize,
    t_len: usize,
    st: &mut StreamState,
    g: &mut Grads,
    sc: &mut Scratch,
    denom: f64,
) {
    let n = m.cfg.n;
    let prev0 = st.prev.clone();
    // Forward.
    for t in 0..t_len {
        if m.train_tau {
            sc.pv[t * n..(t + 1) * n].copy_from_slice(&st.v);
            sc.pi[t * n..(t + 1) * n].copy_from_slice(&st.i);
        }
        let (vp, sp) = (&mut sc.vpre[t * n..(t + 1) * n], &mut sc.spikes[t]);
        mirror_step(m, st, chars[pos + t], &mut sc.drive, vp, sp);
        if m.train_tau {
            sc.drv[t * n..(t + 1) * n].copy_from_slice(&sc.drive);
        }
        let mut l = [0.0; V];
        m.logits(sp, chars, pos + t, &mut l);
        let target = chars[pos + t + 1] as usize;
        g.bits += softmax_bits64(&mut l, target);
        g.spikes += sp.len() as u64;
        l[target] -= 1.0;
        for x in l.iter_mut() {
            *x /= denom;
        }
        sc.dlog[t] = l;
    }
    // Backward.
    sc.lam_v.fill(0.0);
    sc.lam_i.fill(0.0);
    let rec = !m.wrec.is_empty();
    for t in (0..t_len).rev() {
        let dl = sc.dlog[t];
        // Readout and window gradients.
        for c in 0..V {
            g.b[c] += dl[c];
        }
        for &j in &sc.spikes[t] {
            let row = &mut g.r[j as usize * V..j as usize * V + V];
            for c in 0..V {
                row[c] += dl[c];
            }
        }
        for lag in 0..m.cfg.k.min(pos + t + 1) {
            let o = (lag * V + chars[pos + t - lag] as usize) * V;
            for c in 0..V {
                g.ww[o + c] += dl[c];
            }
        }
        // g_s = Rᵀ·dlogits + W_recᵀ·dldd(t+1) − θ·λ_v
        let last = t + 1 == t_len;
        for j in 0..n {
            let row = &m.r[j * V..j * V + V];
            let mut acc = 0.0;
            for c in 0..V {
                acc += row[c] * dl[c];
            }
            if rec && !last {
                let col = &m.wrec[j * n..(j + 1) * n];
                let mut dot = 0.0;
                for i in 0..n {
                    dot += col[i] * sc.dldd[i];
                }
                acc += dot;
            }
            sc.gs[j] = acc - m.theta * sc.lam_v[j];
        }
        let vp = &sc.vpre[t * n..(t + 1) * n];
        if m.spec == Spectrum::Legendre {
            for j in 0..n {
                let d = 1.0 + SURROGATE_BETA * (vp[j] - m.theta).abs();
                sc.dldd[j] = sc.lam_v[j] + sc.gs[j] / (d * d);
            }
            let d = LEG_D;
            for g in 0..n / d {
                let a = &m.leg[g * d * d..(g + 1) * d * d];
                for q in 0..d {
                    let mut acc = 0.0;
                    for p in 0..d {
                        acc += a[p * d + q] * sc.dldd[g * d + p];
                    }
                    sc.lam_v[g * d + q] = acc;
                }
            }
        } else {
            let (a00, a01, a11, c0, c1) = m.entries(chars[pos + t]);
            // Entry gradients are kept per character when the decay is
            // token-dependent.
            let eo = if m.tok() { chars[pos + t] as usize * 6 * n } else { 0 };
            for j in 0..n {
                let d = 1.0 + SURROGATE_BETA * (vp[j] - m.theta).abs();
                let dy_v = sc.lam_v[j] + sc.gs[j] / (d * d);
                let dy_i = sc.lam_i[j];
                sc.dldd[j] = c0[j] * dy_v + c1[j] * dy_i;
                sc.lam_v[j] = a00[j] * dy_v + m.a10[j] * dy_i;
                sc.lam_i[j] = a01[j] * dy_v + a11[j] * dy_i;
                if m.train_tau {
                    let (pv, pi, dr) = (sc.pv[t * n + j], sc.pi[t * n + j], sc.drv[t * n + j]);
                    g.ent[eo + j] += dy_v * pv; // α
                    g.ent[eo + n + j] += dy_i * pi; // β
                    g.ent[eo + 2 * n + j] += dy_v * pi; // γ
                    g.ent[eo + 3 * n + j] += dy_v * dr; // δ
                    g.ent[eo + 4 * n + j] += dy_i * dr; // 1 − β
                    g.ent[eo + 5 * n + j] += dy_i * pv; // a10
                }
            }
        }
        for &j in &m.codes[chars[pos + t] as usize] {
            let col = &mut g.win[j as usize * n..(j as usize + 1) * n];
            for i in 0..n {
                col[i] += sc.dldd[i];
            }
        }
        if rec {
            let sprev: &[u32] = if t == 0 { &prev0 } else { &sc.spikes[t - 1] };
            for &j in sprev {
                let col = &mut g.wrec[j as usize * n..(j as usize + 1) * n];
                for i in 0..n {
                    col[i] += sc.dldd[i];
                }
            }
        }
    }
}

/// d loss / d log τ_m for a trained LIF spectrum:
/// τ_m · Σ_k (d loss / d entry_k)(d entry_k / d τ_m), per neuron, or per
/// character and neuron when the decay is token-dependent.
pub fn lif_tau_grads(m: &Model, g: &Grads, out: &mut [f64]) {
    let n = m.cfg.n;
    if m.tok() {
        for u in 0..V {
            for j in 0..n {
                let tau = m.ttok[u * n + j];
                let (_, dm, _) = lif_entry_grads(tau, m.tau_s, 1.0, 1.0).expect("tau grads");
                let mut acc = 0.0;
                for k in 0..5 {
                    acc += g.ent[u * 6 * n + k * n + j] * dm[k];
                }
                out[u * n + j] = tau * acc;
            }
        }
    } else {
        for j in 0..n {
            let (_, dm, _) = lif_entry_grads(m.taus_m[j], m.tau_s, 1.0, 1.0).expect("tau grads");
            let mut acc = 0.0;
            for k in 0..5 {
                acc += g.ent[k * n + j] * dm[k];
            }
            out[j] = m.taus_m[j] * acc;
        }
    }
}

pub struct Adam64 {
    m: Vec<f64>,
    v: Vec<f64>,
}
impl Adam64 {
    pub fn new(n: usize) -> Self {
        Adam64 { m: vec![0.0; n], v: vec![0.0; n] }
    }
    pub fn step(&mut self, w: &mut [f64], g: &[f64], lr: f64, scale: f64, t: i32) {
        let (b1, b2) = (0.9f64, 0.999f64);
        let (c1, c2) = (1.0 - b1.powi(t), 1.0 - b2.powi(t));
        for i in 0..w.len() {
            let gi = g[i] * scale;
            self.m[i] = b1 * self.m[i] + (1.0 - b1) * gi;
            self.v[i] = b2 * self.v[i] + (1.0 - b2) * gi * gi;
            w[i] -= lr * (self.m[i] / c1) / ((self.v[i] / c2).sqrt() + 1e-8);
        }
    }
}

/// Stateful truncated-BPTT trainer over `streams` contiguous streams.
pub struct Trainer {
    pub streams: usize,
    pub t_len: usize,
    pub threads: usize,
    pub clip: f64,
    /// Hold the recurrent matrix fixed (rung 6 fine-tuning of a compressed
    /// layer): its gradient is dropped before the norm clip and it is not
    /// stepped. Off by default.
    pub freeze_wrec: bool,
    states: Vec<StreamState>,
    grads: Vec<Grads>,
    scratch: Vec<Scratch>,
    opt: [Adam64; 5],
    opt_tau: Adam64,
    opt_om: Adam64,
    gtau: Vec<f64>,
    step: i32,
}

impl Trainer {
    pub fn new(m: &Model, streams: usize, t_len: usize, threads: usize) -> Self {
        let n = m.cfg.n;
        let threads = threads.min(streams).max(1);
        Trainer {
            streams,
            t_len,
            threads,
            clip: 1.0,
            freeze_wrec: false,
            states: vec![StreamState::zeros(n); streams],
            grads: (0..threads).map(|_| Grads::zeros(m)).collect(),
            scratch: (0..threads)
                .map(|_| Scratch {
                    drive: vec![0.0; n],
                    vpre: vec![0.0; t_len * n],
                    spikes: vec![Vec::new(); t_len],
                    dlog: vec![[0.0; V]; t_len],
                    lam_v: vec![0.0; n],
                    lam_i: vec![0.0; n],
                    dldd: vec![0.0; n],
                    gs: vec![0.0; n],
                    pv: vec![0.0; if m.train_tau { t_len * n } else { 0 }],
                    pi: vec![0.0; if m.train_tau { t_len * n } else { 0 }],
                    drv: vec![0.0; if m.train_tau { t_len * n } else { 0 }],
                })
                .collect(),
            opt: [
                Adam64::new(m.win.len()),
                Adam64::new(m.wrec.len()),
                Adam64::new(m.r.len()),
                Adam64::new(V),
                Adam64::new(m.ww.len()),
            ],
            opt_tau: Adam64::new(if m.tok() { n * V } else if m.train_tau { n } else { 0 }),
            opt_om: Adam64::new(if m.train_tau && m.spec == Spectrum::Resonator { n } else { 0 }),
            gtau: vec![0.0; if !m.train_tau { 0 } else if m.tok() { n * V } else if m.spec == Spectrum::Resonator { 2 * n } else { n }],
            step: 0,
        }
    }

    /// One epoch over `chars` (the training split). Stream `s` covers
    /// `[s·len, (s+1)·len)`; states start from zero each epoch. Returns
    /// (train BPC, mean spike rate).
    pub fn epoch(&mut self, m: &mut Model, chars: &[u8], lr: f64) -> (f64, f64) {
        let n = m.cfg.n;
        let len = chars.len() / self.streams;
        let windows = (len - 1) / self.t_len;
        for st in self.states.iter_mut() {
            *st = StreamState::zeros(n);
        }
        let denom = (self.streams * self.t_len) as f64;
        let per = self.streams.div_ceil(self.threads);
        let (mut bits, mut spikes) = (0.0, 0u64);
        for w in 0..windows {
            {
                let model: &Model = m;
                let t_len = self.t_len;
                std::thread::scope(|scope| {
                    for (c, ((sts, g), sc)) in self
                        .states
                        .chunks_mut(per)
                        .zip(self.grads.iter_mut())
                        .zip(self.scratch.iter_mut())
                        .enumerate()
                    {
                        scope.spawn(move || {
                            g.clear();
                            for (k, st) in sts.iter_mut().enumerate() {
                                let s = c * per + k;
                                let pos = s * len + w * t_len;
                                window_pass(model, chars, pos, t_len, st, g, sc, denom);
                            }
                        });
                    }
                });
            }
            let (head, tail) = self.grads.split_at_mut(1);
            let g = &mut head[0];
            for o in tail.iter() {
                g.add(o);
            }
            bits += g.bits;
            spikes += g.spikes;
            // d loss / d log τ_m = τ_m · Σ_k (d loss / d entry_k)(d entry_k / d τ_m).
            let res = m.spec == Spectrum::Resonator;
            if m.train_tau && res {
                // Chain rule through the six entries to (log τ, ω).
                for j in 0..n {
                    let (dl, dw) = res_entry_grads(m.taus_m[j], m.omega[j]);
                    let (mut al, mut aw) = (0.0, 0.0);
                    for k in 0..6 {
                        al += g.ent[k * n + j] * dl[k];
                        aw += g.ent[k * n + j] * dw[k];
                    }
                    self.gtau[j] = al;
                    self.gtau[n + j] = aw;
                }
            } else if m.train_tau {
                lif_tau_grads(m, g, &mut self.gtau);
            }
            if self.freeze_wrec {
                g.wrec.fill(0.0);
            }
            let norm = [&g.win, &g.wrec, &g.r, &g.b, &g.ww, &self.gtau]
                .iter()
                .map(|v| v.iter().map(|x| x * x).sum::<f64>())
                .sum::<f64>()
                .sqrt();
            let scale = if norm > self.clip { self.clip / norm } else { 1.0 };
            self.step += 1;
            let t = self.step;
            self.opt[0].step(&mut m.win, &g.win, lr, scale, t);
            if !self.freeze_wrec {
                self.opt[1].step(&mut m.wrec, &g.wrec, lr, scale, t);
            }
            self.opt[2].step(&mut m.r, &g.r, lr, scale, t);
            self.opt[3].step(&mut m.b, &g.b, lr, scale, t);
            self.opt[4].step(&mut m.ww, &g.ww, lr, scale, t);
            if m.tok() {
                self.opt_tau.step(&mut m.ltok, &self.gtau, lr, scale, t);
                for (x, t) in m.ltok.iter_mut().zip(m.ttok.iter_mut()) {
                    *x = x.clamp(m.tau_lo.ln(), TAU_TRAIN_HI.ln());
                    *t = x.exp();
                }
                m.refresh_tok().expect("refresh");
            } else if m.train_tau && res {
                self.opt_tau.step(&mut m.ltau, &self.gtau[..n], lr, scale, t);
                self.opt_om.step(&mut m.omega, &self.gtau[n..], lr, scale, t);
                for j in 0..n {
                    m.ltau[j] = m.ltau[j].clamp(RES_TAU_LO.ln(), TAU_TRAIN_HI.ln());
                    m.taus_m[j] = m.ltau[j].exp();
                    m.omega[j] = m.omega[j].clamp(0.0, std::f64::consts::PI);
                }
                m.refresh_res();
            } else if m.train_tau {
                self.opt_tau.step(&mut m.ltau, &self.gtau, lr, scale, t);
                for j in 0..n {
                    m.ltau[j] = m.ltau[j].clamp(m.tau_lo.ln(), TAU_TRAIN_HI.ln());
                    m.taus_m[j] = m.ltau[j].exp();
                }
                m.refresh_lif().expect("refresh");
            }
        }
        let preds = (windows * self.t_len * self.streams) as f64;
        (bits / preds, spikes as f64 / (preds * n as f64))
    }
}

/// Result of scoring one range through the crate network.
#[derive(Debug, Clone, Copy, Default)]
pub struct Score {
    pub bpc: f64,
    pub se: f64,
    /// Mean hidden spikes per step, as a fraction of neurons.
    pub rate: f64,
}

/// Step the model **through the crate** over `chars[start..]` from a zero
/// state, and score next-character prediction on each `[a, b)` in `ranges`
/// (positions of the *predicted* character; each `a > start`).
pub fn eval_crate(
    m: &Model,
    chars: &[u8],
    start: usize,
    ranges: &[std::ops::Range<usize>],
) -> Result<Vec<Score>, SnnError> {
    let mut net = m.to_network()?;
    let end = ranges.iter().map(|r| r.end).max().unwrap_or(start);
    let mut sums = vec![(0.0f64, 0.0f64, 0u64, 0u64); ranges.len()];
    let mut input = SpikeVec::new(m.d_in);
    for t in start..end - 1 {
        input.clear();
        for &j in &m.codes[chars[t] as usize] {
            input.push(j);
        }
        let out = net.step(&input)?;
        let target = t + 1;
        for (k, r) in ranges.iter().enumerate() {
            if r.contains(&target) {
                let mut l = [0.0; V];
                m.logits(out.active(), chars, t, &mut l);
                let bits = softmax_bits64(&mut l, chars[target] as usize);
                let s = &mut sums[k];
                s.0 += bits;
                s.1 += bits * bits;
                s.2 += 1;
                s.3 += out.active().len() as u64;
            }
        }
    }
    Ok(sums
        .iter()
        .map(|&(s, ss, cnt, sp)| {
            let nn = cnt as f64;
            let mean = s / nn;
            Score {
                bpc: mean,
                se: ((ss / nn - mean * mean).max(0.0) / nn).sqrt(),
                rate: sp as f64 / (nn * m.cfg.n as f64),
            }
        })
        .collect())
}

/// Mean spike rate of the mirror over `chars` from a zero state.
/// `eval_crate` with the mirror doing the stepping. The only way to score a
/// token-dependent operator, which the crate's fixed-operator network
/// cannot step.
pub fn eval_mirror(m: &Model, chars: &[u8], start: usize, ranges: &[std::ops::Range<usize>]) -> Vec<Score> {
    let n = m.cfg.n;
    let mut st = StreamState::zeros(n);
    let (mut drive, mut vpre, mut out) = (vec![0.0; n], vec![0.0; n], Vec::new());
    let end = ranges.iter().map(|r| r.end).max().unwrap_or(start);
    let mut sums = vec![(0.0f64, 0.0f64, 0u64, 0u64); ranges.len()];
    for t in start..end - 1 {
        mirror_step(m, &mut st, chars[t], &mut drive, &mut vpre, &mut out);
        let target = t + 1;
        for (k, r) in ranges.iter().enumerate() {
            if r.contains(&target) {
                let mut l = [0.0; V];
                m.logits(&out, chars, t, &mut l);
                let bits = softmax_bits64(&mut l, chars[target] as usize);
                let s = &mut sums[k];
                s.0 += bits;
                s.1 += bits * bits;
                s.2 += 1;
                s.3 += out.len() as u64;
            }
        }
    }
    sums.iter()
        .map(|&(s, ss, cnt, sp)| {
            let nn = cnt as f64;
            let mean = s / nn;
            Score {
                bpc: mean,
                se: ((ss / nn - mean * mean).max(0.0) / nn).sqrt(),
                rate: sp as f64 / (nn * m.cfg.n as f64),
            }
        })
        .collect()
}

/// Gate G2b of rung 5. On a sequence that repeats character `u`, a
/// token-dependent model has a fixed operator; build that operator as a
/// crate network and compare spikes. Returns (identical, any spike).
pub fn token_matches_crate(m: &Model, u: u8, steps: usize) -> Result<(bool, bool), SnnError> {
    assert!(m.tok());
    let opts = Opts {
        tau_s: m.tau_s,
        tau_lo: m.tau_lo,
        taus: Some(m.taus_for_token(u as usize)),
        zero_omega: false,
        token_tau: false,
    };
    let mut fixed = Model::with_opts(m.cfg, m.spec, false, &opts)?;
    fixed.win = m.win.clone();
    fixed.wrec = m.wrec.clone();
    let mut net = fixed.to_network()?;
    let n = m.cfg.n;
    let mut st = StreamState::zeros(n);
    let (mut drive, mut vpre, mut out) = (vec![0.0; n], vec![0.0; n], Vec::new());
    let mut input = SpikeVec::new(m.d_in);
    let mut any = false;
    for _ in 0..steps {
        mirror_step(m, &mut st, u, &mut drive, &mut vpre, &mut out);
        input.clear();
        for &j in &m.codes[u as usize] {
            input.push(j);
        }
        if net.step(&input)?.active() != out.as_slice() {
            return Ok((false, any));
        }
        any |= !out.is_empty();
    }
    Ok((true, any))
}

pub fn mirror_rate(m: &Model, chars: &[u8], skip: usize) -> f64 {
    let n = m.cfg.n;
    let mut st = StreamState::zeros(n);
    let (mut drive, mut vpre, mut out) = (vec![0.0; n], vec![0.0; n], Vec::new());
    let mut total = 0u64;
    for (t, &ch) in chars.iter().enumerate() {
        mirror_step(m, &mut st, ch, &mut drive, &mut vpre, &mut out);
        if t >= skip {
            total += out.len() as u64;
        }
    }
    total as f64 / ((chars.len() - skip) * n) as f64
}

/// Build a model whose initial spike rate on `calib` (after `skip` warm-up
/// characters) meets `target`, by 24 steps of geometric bisection on g_in.
pub fn calibrated(
    cfg: ModelCfg,
    calib: &[u8],
    skip: usize,
    target: f64,
) -> Result<(Model, f64), SnnError> {
    calibrated_spec(cfg, Spectrum::LogSpaced, false, calib, skip, target)
}

/// As [`calibrated_spec`], with the default options.
pub fn calibrated_spec(
    cfg: ModelCfg,
    spec: Spectrum,
    train_tau: bool,
    calib: &[u8],
    skip: usize,
    target: f64,
) -> Result<(Model, f64), SnnError> {
    calibrated_opts(cfg, spec, train_tau, &Opts::default(), calib, skip, target)
}

/// As [`calibrated`], for any spectrum and options.
pub fn calibrated_opts(
    mut cfg: ModelCfg,
    spec: Spectrum,
    train_tau: bool,
    opts: &Opts,
    calib: &[u8],
    skip: usize,
    target: f64,
) -> Result<(Model, f64), SnnError> {
    let (mut lo, mut hi) = (0.1f64, 100.0f64);
    for _ in 0..24 {
        cfg.g_in = (lo * hi).sqrt();
        let m = Model::with_opts(cfg, spec, train_tau, opts)?;
        if mirror_rate(&m, calib, skip) < target {
            lo = cfg.g_in;
        } else {
            hi = cfg.g_in;
        }
    }
    cfg.g_in = (lo * hi).sqrt();
    let m = Model::with_opts(cfg, spec, train_tau, opts)?;
    let rate = mirror_rate(&m, calib, skip);
    Ok((m, rate))
}

/// Run-time gate: the mirror and the crate must emit identical spikes.
/// Returns the number of steps compared.
pub fn mirror_matches_crate(m: &Model, chars: &[u8]) -> Result<bool, SnnError> {
    let n = m.cfg.n;
    let mut net = m.to_network()?;
    let mut st = StreamState::zeros(n);
    let (mut drive, mut vpre, mut out) = (vec![0.0; n], vec![0.0; n], Vec::new());
    let mut input = SpikeVec::new(m.d_in);
    let mut any = false;
    for &ch in chars {
        mirror_step(m, &mut st, ch, &mut drive, &mut vpre, &mut out);
        input.clear();
        for &j in &m.codes[ch as usize] {
            input.push(j);
        }
        let c = net.step(&input)?;
        if c.active() != out.as_slice() {
            return Ok(false);
        }
        any |= !out.is_empty();
    }
    Ok(any)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synth(len: usize, seed: u64) -> Vec<u8> {
        let mut rng = Rng::new(seed);
        (0..len).map(|_| (rng.next_u64() % V as u64) as u8).collect()
    }

    #[test]
    fn mirror_and_crate_agree_for_every_encoding() {
        let chars = synth(3000, 7);
        for enc in [Encoding::OneHot, Encoding::Sparse, Encoding::Artic] {
            for rho0 in [0.0, 1.0] {
                let cfg = ModelCfg { n: 48, enc, rho0, g_in: 3.0, k: 0, seed: 11 };
                let m = Model::new(cfg).unwrap();
                assert!(mirror_matches_crate(&m, &chars).unwrap(), "{enc:?} rho0={rho0}");
            }
        }
    }

    #[test]
    fn mirror_and_crate_agree_for_every_spectrum() {
        let chars = synth(3000, 7);
        for spec in [Spectrum::LogSpaced, Spectrum::Shared8, Spectrum::Resonator, Spectrum::Legendre] {
            for rho0 in [0.0, 1.0] {
                let cfg = ModelCfg { n: 48, enc: Encoding::OneHot, rho0, g_in: 3.0, k: 0, seed: 11 };
                let m = Model::with_spectrum(cfg, spec, false).unwrap();
                assert!(mirror_matches_crate(&m, &chars).unwrap(), "{spec:?} rho0={rho0}");
            }
        }
    }

    /// Training τ moves the time constants, keeps them in bounds, and the
    /// mirror still matches the crate afterwards.
    #[test]
    fn trained_tau_stays_consistent_with_the_crate() {
        let chars = synth(4000, 9);
        let cfg = ModelCfg { n: 48, enc: Encoding::OneHot, rho0: 0.5, g_in: 3.0, k: 0, seed: 2 };
        let mut m = Model::with_spectrum(cfg, Spectrum::Shared8, true).unwrap();
        let mut tr = Trainer::new(&m, 4, 32, 2);
        tr.epoch(&mut m, &chars, 0.01);
        assert!(m.taus_m.iter().any(|&t| (t - 8.0).abs() > 1e-6));
        assert!(m.taus_m.iter().all(|&t| (TAU_TRAIN_LO..=TAU_TRAIN_HI).contains(&t)));
        assert!(mirror_matches_crate(&m, &chars).unwrap());
    }

    /// Gate G4, training part: a trained resonator moves τ and ω, keeps
    /// them inside the clamps, round-trips through save/load, and the
    /// mirror still matches the crate.
    #[test]
    fn trained_resonator_stays_consistent_with_the_crate() {
        let chars = synth(4000, 9);
        let cfg = ModelCfg { n: 48, enc: Encoding::OneHot, rho0: 0.5, g_in: 3.0, k: 0, seed: 2 };
        let fixed = Model::with_spectrum(cfg, Spectrum::Resonator, false).unwrap();
        let mut m = Model::with_spectrum(cfg, Spectrum::Resonator, true).unwrap();
        assert_eq!(fixed.a00, m.a00);
        let (t0, w0) = (m.taus_m.clone(), m.omega.clone());
        let mut re = m.clone();
        re.refresh_res();
        assert_eq!((&re.a00, &re.a01, &re.a10, &re.a11, &re.c0), (&m.a00, &m.a01, &m.a10, &m.a11, &m.c0));
        let mut tr = Trainer::new(&m, 4, 32, 2);
        tr.epoch(&mut m, &chars, 0.01);
        assert!(m.taus_m.iter().zip(&t0).any(|(a, b)| (a - b).abs() > 1e-6));
        assert!(m.omega.iter().zip(&w0).any(|(a, b)| (a - b).abs() > 1e-6));
        assert!(m.taus_m.iter().all(|&t| (RES_TAU_LO * 0.999999..=TAU_TRAIN_HI * 1.000001).contains(&t)));
        assert!(m.omega.iter().all(|&w| (0.0..=std::f64::consts::PI).contains(&w)));
        assert!(mirror_matches_crate(&m, &chars).unwrap());
        let path = std::env::temp_dir().join("kslm-rtau-test.bin");
        m.save(path.to_str().unwrap()).unwrap();
        let back = Model::load_spec(cfg, Spectrum::Resonator, true, path.to_str().unwrap()).unwrap();
        assert_eq!(back.a00, m.a00);
        assert_eq!(back.omega, m.omega);
    }

    /// Gate G5: the control arms are what they claim.
    #[test]
    fn control_arms_are_what_they_claim() {
        let chars = synth(4000, 9);
        let cfg = ModelCfg { n: 48, enc: Encoding::OneHot, rho0: 0.5, g_in: 3.0, k: 0, seed: 2 };
        // Z: arm R with ω = 0; the second state variable stays exactly zero.
        let z = Model::with_opts(cfg, Spectrum::Resonator, false, &Opts { zero_omega: true, ..Opts::default() }).unwrap();
        let r = Model::with_spectrum(cfg, Spectrum::Resonator, false).unwrap();
        for j in 0..48 {
            let rho = 1.0 - r.c0[j];
            assert!((z.a00[j] - rho).abs() < 1e-15 && z.a11[j] == z.a00[j]);
            assert!(z.a01[j] == 0.0 && z.a10[j] == 0.0 && z.c0[j] == r.c0[j] && z.c1[j] == 0.0);
        }
        let mut st = StreamState::zeros(48);
        let (mut drive, mut vpre, mut out) = (vec![0.0; 48], vec![0.0; 48], Vec::new());
        let mut spikes = 0;
        for &c in &chars[..2000] {
            mirror_step(&z, &mut st, c, &mut drive, &mut vpre, &mut out);
            spikes += out.len();
            assert!(st.i.iter().all(|&u| u == 0.0));
        }
        assert!(spikes > 0);
        assert!(mirror_matches_crate(&z, &chars).unwrap());
        // T: a transplanted trained spectrum reproduces the donor's operator.
        let mut donor = Model::with_spectrum(cfg, Spectrum::Shared8, true).unwrap();
        Trainer::new(&donor, 4, 32, 2).epoch(&mut donor, &chars, 0.01);
        let t = Model::with_opts(cfg, Spectrum::Shared8, false, &Opts { taus: Some(donor.taus_m.clone()), ..Opts::default() }).unwrap();
        assert_eq!((&t.a00, &t.a01, &t.a11, &t.c0, &t.c1), (&donor.a00, &donor.a01, &donor.a11, &donor.c0, &donor.c1));
        assert!(mirror_matches_crate(&t, &chars).unwrap());
        // F: every neuron at 0.6.
        let f = Model::with_opts(cfg, Spectrum::Shared8, false, &Opts { taus: Some(vec![0.6; 48]), ..Opts::default() }).unwrap();
        assert!(f.taus_m.iter().all(|&x| x == 0.6));
        assert!(mirror_matches_crate(&f, &chars).unwrap());
        // E: τ_s = 0.25, clamp 0.3.
        let eo = Opts { tau_s: 0.25, tau_lo: 0.3, ..Opts::default() };
        let mut e = Model::with_opts(cfg, Spectrum::Shared8, true, &eo).unwrap();
        let base = Model::with_spectrum(cfg, Spectrum::Shared8, true).unwrap();
        assert!(e.tau_s == 0.25 && e.a11 != base.a11);
        Trainer::new(&e, 4, 32, 2).epoch(&mut e, &chars, 0.05);
        assert!(e.taus_m.iter().all(|&x| (0.3 * 0.999999..=TAU_TRAIN_HI).contains(&x)));
        assert!(e.taus_m.iter().any(|&x| x < 7.9));
        assert!(mirror_matches_crate(&e, &chars).unwrap());
        let path = std::env::temp_dir().join("kslm-e-test.bin");
        e.save(path.to_str().unwrap()).unwrap();
        let back = Model::load_opts(cfg, Spectrum::Shared8, true, &eo, path.to_str().unwrap()).unwrap();
        assert_eq!((&back.a00, &back.a11), (&e.a00, &e.a11));
    }

    /// The readout, bias and window gradients are exact (no surrogate on
    /// that path): check them against central finite differences.
    #[test]
    fn token_decay_reduces_to_arm_e_and_passes_its_gates() {
        let chars = synth(4000, 9);
        let cfg = ModelCfg { n: 48, enc: Encoding::OneHot, rho0: 0.5, g_in: 3.0, k: 0, seed: 2 };
        let eo = Opts { tau_s: 0.25, tau_lo: 0.3, ..Opts::default() };
        let ao = Opts { token_tau: true, ..eo.clone() };
        let mut e = Model::with_opts(cfg, Spectrum::Shared8, true, &eo).unwrap();
        let mut a = Model::with_opts(cfg, Spectrum::Shared8, true, &ao).unwrap();
        assert!(a.tok() && !e.tok() && a.win == e.win && a.wrec == e.wrec);
        assert!(a.ta00[..48] == e.a00[..] && a.tc0[48..96] == e.c0[..] && a.ta11[26 * 48..] == e.a11[..]);
        // G2c: untrained, through the token-dependent path, same spikes as the crate.
        assert!(mirror_matches_crate(&a, &chars).unwrap());
        // G2a: the mirror scores arm E as the crate does.
        let mut rng = Rng::new(4);
        for x in e.r.iter_mut() {
            *x = 0.3 * rng.normal();
        }
        a.r = e.r.clone();
        let (c, mi) = (eval_crate(&e, &chars, 0, &[100..4000]).unwrap()[0], eval_mirror(&e, &chars, 0, &[100..4000])[0]);
        assert!((c.bpc - mi.bpc).abs() < 1e-12 && c.rate == mi.rate);
        // G3: with tied time constants the per-character gradients sum to arm E's.
        let (pos, t_len) = (5, 64);
        let grads = |m: &Model| {
            let mut tr = Trainer::new(m, 1, t_len, 1);
            let mut g = Grads::zeros(m);
            let mut st = StreamState::zeros(48);
            window_pass(m, &chars, pos, t_len, &mut st, &mut g, &mut tr.scratch[0], t_len as f64);
            let mut out = vec![0.0; if m.tok() { 48 * V } else { 48 }];
            lif_tau_grads(m, &g, &mut out);
            (g, out)
        };
        let ((ge, te), (ga, ta)) = (grads(&e), grads(&a));
        assert_eq!((&ge.win, &ge.wrec, &ge.r), (&ga.win, &ga.wrec, &ga.r));
        assert!(te.iter().any(|x| x.abs() > 1e-6));
        for j in 0..48 {
            let sum: f64 = (0..V).map(|u| ta[u * 48 + j]).sum();
            assert!((sum - te[j]).abs() < 1e-9, "neuron {j}: {sum} vs {}", te[j]);
        }
        // Training separates the characters; every character still matches the crate.
        Trainer::new(&a, 4, 32, 2).epoch(&mut a, &chars, 0.05);
        let (t0, t1) = (a.taus_for_token(0), a.taus_for_token(1));
        assert!(t0.iter().zip(&t1).any(|(x, y)| (x - y).abs() > 1e-6));
        assert!(a.ttok.iter().all(|t| (0.3 * 0.999999..=TAU_TRAIN_HI).contains(t)));
        assert_eq!((&a.ta00[..48], &a.tc0[..48]).0.len(), 48);
        let mut spiked = 0;
        for u in 0..V as u8 {
            let (same, any) = token_matches_crate(&a, u, 2000).unwrap();
            assert!(same, "character {u}");
            spiked += any as usize;
        }
        assert!(spiked > 0);
        let path = std::env::temp_dir().join("kslm-a-test.bin");
        a.save(path.to_str().unwrap()).unwrap();
        let back = Model::load_opts(cfg, Spectrum::Shared8, true, &ao, path.to_str().unwrap()).unwrap();
        assert_eq!((&back.ta00, &back.tc0, &back.r), (&a.ta00, &a.tc0, &a.r));
        // Arm E is untouched by the token path: one epoch gives one τ per neuron.
        Trainer::new(&e, 4, 32, 2).epoch(&mut e, &chars, 0.05);
        assert!(mirror_matches_crate(&e, &chars).unwrap());
    }

    #[test]
    fn smooth_gradients_match_finite_differences() {
        let chars = synth(200, 3);
        let cfg = ModelCfg { n: 24, enc: Encoding::OneHot, rho0: 1.0, g_in: 3.0, k: 3, seed: 5 };
        let mut m = Model::new(cfg).unwrap();
        let mut rng = Rng::new(99);
        for x in m.r.iter_mut().chain(m.b.iter_mut()).chain(m.ww.iter_mut()) {
            *x = 0.3 * rng.normal();
        }
        let (pos, t_len) = (5, 40);
        let loss = |m: &Model| {
            let mut tr = Trainer::new(m, 1, t_len, 1);
            let mut g = Grads::zeros(m);
            let mut st = StreamState::zeros(24);
            window_pass(m, &chars, pos, t_len, &mut st, &mut g, &mut tr.scratch[0], t_len as f64);
            (g.bits * std::f64::consts::LN_2 / t_len as f64, g)
        };
        let (_, g) = loss(&m);
        let h = 1e-6;
        for (which, idx) in [(0, 7usize), (0, 200), (1, 4), (2, 30), (2, 100)] {
            let (an, mut plus, mut minus) = match which {
                0 => (g.r[idx], m.clone(), m.clone()),
                1 => (g.b[idx], m.clone(), m.clone()),
                _ => (g.ww[idx], m.clone(), m.clone()),
            };
            match which {
                0 => { plus.r[idx] += h; minus.r[idx] -= h; }
                1 => { plus.b[idx] += h; minus.b[idx] -= h; }
                _ => { plus.ww[idx] += h; minus.ww[idx] -= h; }
            }
            let fd = (loss(&plus).0 - loss(&minus).0) / (2.0 * h);
            assert!((fd - an).abs() < 1e-7, "param {which}/{idx}: fd {fd} vs {an}");
        }
    }
}

// ---------------------------------------------------------------- weights I/O

fn put(out: &mut Vec<u8>, xs: &[f64]) {
    for x in xs {
        out.extend_from_slice(&x.to_le_bytes());
    }
}

impl Model {
    /// Save the trained arrays (little-endian f64: win, wrec, r, b, ww). The
    /// configuration is not stored; `load` needs the same `ModelCfg`.
    pub fn save(&self, path: &str) -> std::io::Result<()> {
        let mut out = Vec::new();
        for a in [&self.win, &self.wrec, &self.r, &self.b, &self.ww] {
            put(&mut out, a);
        }
        if self.train_tau {
            put(&mut out, &self.taus_m);
            put(&mut out, &self.omega);
        }
        put(&mut out, &self.ttok);
        std::fs::write(path, out)
    }

    pub fn load(cfg: ModelCfg, path: &str) -> std::io::Result<Model> {
        Self::load_spec(cfg, Spectrum::LogSpaced, false, path)
    }

    /// As [`Model::load`], for any spectrum; with `train_tau` the file also
    /// carries the trained membrane time constants.
    pub fn load_spec(cfg: ModelCfg, spec: Spectrum, train_tau: bool, path: &str) -> std::io::Result<Model> {
        Self::load_opts(cfg, spec, train_tau, &Opts::default(), path)
    }

    pub fn load_opts(cfg: ModelCfg, spec: Spectrum, train_tau: bool, opts: &Opts, path: &str) -> std::io::Result<Model> {
        let mut m = Model::with_opts(cfg, spec, train_tau, opts)
            .map_err(|e| std::io::Error::other(format!("{e:?}")))?;
        let bytes = std::fs::read(path)?;
        let total: usize = m.n_params() + if train_tau { m.taus_m.len() + m.omega.len() } else { 0 } + m.ltok.len();
        if bytes.len() != total * 8 {
            return Err(std::io::Error::other(format!(
                "{path}: {} bytes, expected {}", bytes.len(), total * 8
            )));
        }
        let mut it = bytes.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap()));
        for a in [&mut m.win, &mut m.wrec, &mut m.r, &mut m.b, &mut m.ww] {
            for x in a.iter_mut() {
                *x = it.next().unwrap();
            }
        }
        if train_tau {
            for x in m.taus_m.iter_mut() {
                *x = it.next().unwrap();
            }
            m.ltau = m.taus_m.iter().map(|t| t.ln()).collect();
            if spec == Spectrum::Resonator {
                for x in m.omega.iter_mut() {
                    *x = it.next().unwrap();
                }
                m.refresh_res();
            } else {
                m.refresh_lif().map_err(|e| std::io::Error::other(format!("{e:?}")))?;
            }
        }
        if m.tok() {
            for (x, t) in m.ltok.iter_mut().zip(m.ttok.iter_mut()) {
                *t = it.next().unwrap();
                *x = t.ln();
            }
            m.refresh_tok().map_err(|e| std::io::Error::other(format!("{e:?}")))?;
        }
        Ok(m)
    }
}
