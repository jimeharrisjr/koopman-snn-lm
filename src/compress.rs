//! Rung 6: low-rank replacements for a trained recurrent matrix
//! (docs/31-rung6-preregistration.md).
//!
//! The layer is `x' = A x + B_s s + B_u u` with `A` and `B_u` known in closed
//! form. The spike-control block is the recurrent matrix `W`. Its best rank-r
//! fit to recorded data is `Q_r Q_rᵀ W`, with `Q_r` the leading eigenvectors
//! of the second moment of the recurrent drive `d_t = W s_t` ([`Dmdc`]).
//! [`Svd`] is the same truncation without data.
//!
//! All matrices are flat, column-major: `w[j * n + i]` is row `i`, column `j`
//! (column `j` is what presynaptic neuron `j` adds), as `Model::wrec`.

use crate::snn::{mirror_step, Model, StreamState};
use faer::{Mat, Side};

/// `Σ_t s_t s_tᵀ` over `chars[skip..]`, the trained model stepping from a
/// zero state at `chars[0]`; `s_t` are the spikes that drive step `t`.
pub fn spike_gram(m: &Model, chars: &[u8], skip: usize) -> Vec<f64> {
    let n = m.cfg.n;
    let mut c = vec![0.0; n * n];
    let mut st = StreamState::zeros(n);
    let (mut drive, mut vpre, mut out) = (vec![0.0; n], vec![0.0; n], Vec::new());
    for (t, &ch) in chars.iter().enumerate() {
        if t >= skip {
            for &a in &st.prev {
                let col = &mut c[a as usize * n..(a as usize + 1) * n];
                for &b in &st.prev {
                    col[b as usize] += 1.0;
                }
            }
        }
        mirror_step(m, &mut st, ch, &mut drive, &mut vpre, &mut out);
    }
    c
}

fn to_mat(a: &[f64], n: usize) -> Mat<f64> {
    Mat::from_fn(n, n, |i, j| a[j * n + i])
}

fn from_mat(a: &Mat<f64>) -> Vec<f64> {
    let (r, c) = (a.nrows(), a.ncols());
    let mut out = vec![0.0; r * c];
    for j in 0..c {
        for i in 0..r {
            out[j * r + i] = a[(i, j)];
        }
    }
    out
}

/// Data-weighted compression: the leading modes of the recurrent drive.
pub struct Dmdc {
    n: usize,
    /// Eigenvectors of `W C Wᵀ`, columns in descending eigenvalue order.
    pub q: Vec<f64>,
    /// Eigenvalues, descending (drive energy per mode).
    pub energy: Vec<f64>,
    /// `Qᵀ W`, row `k` at `qtw[j * n + k]`.
    qtw: Vec<f64>,
}

impl Dmdc {
    /// `gram` is [`spike_gram`] of the model that owns `w`.
    pub fn new(w: &[f64], gram: &[f64], n: usize) -> Self {
        let (wm, cm) = (to_mat(w, n), to_mat(gram, n));
        let mm = &wm * &cm * wm.transpose();
        // Symmetrize against rounding before the solver reads one triangle.
        let sym = Mat::from_fn(n, n, |i, j| 0.5 * (mm[(i, j)] + mm[(j, i)]));
        let evd = sym.self_adjoint_eigen(Side::Lower).expect("eigendecomposition");
        let (u, s) = (evd.U(), evd.S().column_vector());
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| s[b].total_cmp(&s[a]));
        let q = Mat::from_fn(n, n, |i, k| u[(i, order[k])]);
        let qtw = q.transpose() * &wm;
        Dmdc { n, energy: order.iter().map(|&k| s[k].max(0.0)).collect(), q: from_mat(&q), qtw: from_mat(&qtw) }
    }

    /// `Q_r Q_rᵀ W`.
    pub fn rank(&self, r: usize) -> Vec<f64> {
        let n = self.n;
        let mut out = vec![0.0; n * n];
        for j in 0..n {
            let col = &mut out[j * n..(j + 1) * n];
            for k in 0..r.min(n) {
                let (c, qk) = (self.qtw[j * n + k], &self.q[k * n..(k + 1) * n]);
                for i in 0..n {
                    col[i] += qk[i] * c;
                }
            }
        }
        out
    }

    /// Share of the drive energy in the leading `r` modes.
    pub fn share(&self, r: usize) -> f64 {
        self.energy[..r.min(self.n)].iter().sum::<f64>() / self.energy.iter().sum::<f64>()
    }
}

/// Plain truncated singular value decomposition.
pub struct Svd {
    n: usize,
    u: Vec<f64>,
    /// Singular values, descending.
    pub s: Vec<f64>,
    v: Vec<f64>,
}

impl Svd {
    pub fn new(w: &[f64], n: usize) -> Self {
        let wm = to_mat(w, n);
        let svd = wm.svd().expect("svd");
        let (u, s, v) = (svd.U(), svd.S().column_vector(), svd.V());
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| s[b].total_cmp(&s[a]));
        Svd {
            n,
            u: from_mat(&Mat::from_fn(n, n, |i, k| u[(i, order[k])])),
            s: order.iter().map(|&k| s[k]).collect(),
            v: from_mat(&Mat::from_fn(n, n, |i, k| v[(i, order[k])])),
        }
    }

    /// `U_r S_r V_rᵀ`.
    pub fn rank(&self, r: usize) -> Vec<f64> {
        let n = self.n;
        let mut out = vec![0.0; n * n];
        for j in 0..n {
            let col = &mut out[j * n..(j + 1) * n];
            for k in 0..r.min(n) {
                let (c, uk) = (self.s[k] * self.v[k * n + j], &self.u[k * n..(k + 1) * n]);
                for i in 0..n {
                    col[i] += uk[i] * c;
                }
            }
        }
        out
    }

    /// Share of the squared singular values in the leading `r`.
    pub fn share(&self, r: usize) -> f64 {
        let sq = |x: &[f64]| x.iter().map(|s| s * s).sum::<f64>();
        sq(&self.s[..r.min(self.n)]) / sq(&self.s)
    }
}

/// `Σ_t ‖(W − W')s_t‖²` from the spike second moment: `tr(E C Eᵀ)`.
pub fn drive_error(w: &[f64], w2: &[f64], gram: &[f64], n: usize) -> f64 {
    let e = Mat::from_fn(n, n, |i, j| w[j * n + i] - w2[j * n + i]);
    let ec = &e * to_mat(gram, n);
    let mut tr = 0.0;
    for i in 0..n {
        for j in 0..n {
            tr += ec[(i, j)] * e[(i, j)];
        }
    }
    tr
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reservoir::Rng;
    use crate::encoding::Encoding;
    use crate::snn::{ModelCfg, Opts, Spectrum, Trainer};

    fn model() -> (Model, Vec<u8>) {
        let mut rng = Rng::new(11);
        let chars: Vec<u8> = (0..6000).map(|_| (rng.next_u64() % 27) as u8).collect();
        let cfg = ModelCfg { n: 40, enc: Encoding::OneHot, rho0: 0.5, g_in: 3.0, k: 0, seed: 5 };
        let o = Opts { tau_s: 0.25, tau_lo: 0.3, ..Opts::default() };
        (Model::with_opts(cfg, Spectrum::Shared8, true, &o).unwrap(), chars)
    }

    fn rel(a: &[f64], b: &[f64]) -> f64 {
        let d: f64 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum();
        (d / a.iter().map(|x| x * x).sum::<f64>()).sqrt()
    }

    /// Gate G3 of docs/31.
    #[test]
    fn compressions_are_exact_at_full_rank_low_rank_below_and_dmdc_is_optimal_on_its_data() {
        let (m, chars) = model();
        let n = m.cfg.n;
        let gram = spike_gram(&m, &chars, 100);
        assert!(gram.iter().sum::<f64>() > 1000.0, "the test model must spike");
        let (d, s) = (Dmdc::new(&m.wrec, &gram, n), Svd::new(&m.wrec, n));
        assert!(rel(&m.wrec, &s.rank(n)) < 1e-8);
        // DMDc at full rank is exact on every direction the data excites.
        assert!(drive_error(&m.wrec, &d.rank(n), &gram, n).abs() < 1e-8 * drive_error(&m.wrec, &vec![0.0; n * n], &gram, n));
        assert!((d.share(n) - 1.0).abs() < 1e-12 && (s.share(n) - 1.0).abs() < 1e-12);
        for r in [1, 4, 10, 20] {
            for w in [d.rank(r), s.rank(r)] {
                let sv = Svd::new(&w, n).s;
                assert!(sv[r] < 1e-9 * sv[0], "rank above {r}: {} vs {}", sv[r], sv[0]);
            }
            let (ed, es) = (drive_error(&m.wrec, &d.rank(r), &gram, n), drive_error(&m.wrec, &s.rank(r), &gram, n));
            assert!(ed <= es * (1.0 + 1e-9), "rank {r}: DMDc drive error {ed} above SVD {es}");
        }
    }

    /// Gate G4 of docs/31.
    #[test]
    fn frozen_recurrent_matrix_does_not_move() {
        let (mut m, chars) = model();
        let before = (m.wrec.clone(), m.win.clone());
        let mut tr = Trainer::new(&m, 4, 32, 2);
        tr.freeze_wrec = true;
        tr.epoch(&mut m, &chars, 0.01);
        assert!(m.wrec == before.0, "the frozen recurrent matrix moved");
        assert!(m.win != before.1, "nothing trained");
    }
}
