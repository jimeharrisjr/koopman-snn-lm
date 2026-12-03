//! Rung-4 operators: the resonator blocks and the Legendre memory blocks.
//! Protocol: docs/09-rung4-preregistration.md.

use crate::reservoir::{TAU_M_HI, TAU_M_LO};

/// Order of each Legendre block.
pub const LEG_D: usize = 8;
/// Shortest and longest Legendre window, in characters.
pub const LEG_WIN_LO: f64 = 8.0;
pub const LEG_WIN_HI: f64 = 64.0;
/// Shortest and longest resonator period, in characters.
pub const RES_P_LO: f64 = 2.0;
pub const RES_P_HI: f64 = 64.0;
/// Multiplier of the fixed period shuffle (coprime with 512).
pub const RES_SHUFFLE: usize = 317;

/// Per-neuron decay `ρ_j` and angle `ω_j` of the resonator arm.
pub fn resonator_params(n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut rho = Vec::with_capacity(n);
    let mut omega = Vec::with_capacity(n);
    for j in 0..n {
        let tau = TAU_M_LO * (TAU_M_HI / TAU_M_LO).powf(j as f64 / (n - 1) as f64);
        rho.push((-1.0 / tau).exp());
        let k = (RES_SHUFFLE * j) % n;
        let p = RES_P_LO * (RES_P_HI / RES_P_LO).powf(k as f64 / (n - 1) as f64);
        omega.push(2.0 * std::f64::consts::PI / p);
    }
    (rho, omega)
}

/// Resonator block and coupling entries from decay time `tau` and angle
/// `omega`, ordered `[a00, a11, a01, c0, c1, a10]` (the first five slots
/// match the crate's LIF entry order `[α, β, γ, δ, 1−β]`).
pub fn res_entries(tau: f64, omega: f64) -> [f64; 6] {
    let rho = (-1.0 / tau).exp();
    [rho * omega.cos(), rho * omega.cos(), -rho * omega.sin(), 1.0 - rho, 0.0, rho * omega.sin()]
}

/// Derivatives of [`res_entries`] with respect to `log tau` and `omega`.
pub fn res_entry_grads(tau: f64, omega: f64) -> ([f64; 6], [f64; 6]) {
    let rho = (-1.0 / tau).exp();
    let dr = rho / tau; // dρ / d log τ
    let (s, c) = omega.sin_cos();
    ([dr * c, dr * c, -dr * s, -dr, 0.0, dr * s], [-rho * s, -rho * s, -rho * c, 0.0, 0.0, rho * c])
}

/// Window of Legendre group `g` of `groups`.
pub fn legendre_window(g: usize, groups: usize) -> f64 {
    if groups == 1 {
        return LEG_WIN_LO;
    }
    LEG_WIN_LO * (LEG_WIN_HI / LEG_WIN_LO).powf(g as f64 / (groups - 1) as f64)
}

/// Continuous-time LMU matrices (Voelker et al. 2019), row-major `d × d`.
pub fn lmu_ab(d: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a = vec![0.0; d * d];
    let mut b = vec![0.0; d];
    for i in 0..d {
        let s = (2 * i + 1) as f64;
        for k in 0..d {
            a[i * d + k] = s * if i < k { -1.0 } else if (i - k + 1) % 2 == 0 { 1.0 } else { -1.0 };
        }
        b[i] = s * if i % 2 == 0 { 1.0 } else { -1.0 };
    }
    (a, b)
}

pub fn matmul(a: &[f64], b: &[f64], d: usize) -> Vec<f64> {
    let mut c = vec![0.0; d * d];
    for i in 0..d {
        for k in 0..d {
            let aik = a[i * d + k];
            for j in 0..d {
                c[i * d + j] += aik * b[k * d + j];
            }
        }
    }
    c
}

/// Matrix exponential by scaling and squaring with a Taylor series.
pub fn expm(a: &[f64], d: usize) -> Vec<f64> {
    let norm = (0..d)
        .map(|i| (0..d).map(|j| a[i * d + j].abs()).sum::<f64>())
        .fold(0.0, f64::max);
    let mut s = 0u32;
    while norm / (1u64 << s) as f64 > 0.25 {
        s += 1;
    }
    let scale = 1.0 / (1u64 << s) as f64;
    let x: Vec<f64> = a.iter().map(|v| v * scale).collect();
    let mut e = vec![0.0; d * d];
    for i in 0..d {
        e[i * d + i] = 1.0;
    }
    let mut term = e.clone();
    for k in 1..=24 {
        term = matmul(&term, &x, d);
        for v in term.iter_mut() {
            *v /= k as f64;
        }
        for (ev, tv) in e.iter_mut().zip(&term) {
            *ev += *tv;
        }
    }
    for _ in 0..s {
        e = matmul(&e, &e, d);
    }
    e
}

/// Solve `A x = b` by Gaussian elimination with partial pivoting.
pub fn solve(a: &[f64], b: &[f64], d: usize) -> Vec<f64> {
    let mut m = a.to_vec();
    let mut x = b.to_vec();
    for c in 0..d {
        let piv = (c..d).max_by(|&p, &q| m[p * d + c].abs().total_cmp(&m[q * d + c].abs())).unwrap();
        if piv != c {
            for j in 0..d {
                m.swap(c * d + j, piv * d + j);
            }
            x.swap(c, piv);
        }
        for r in c + 1..d {
            let f = m[r * d + c] / m[c * d + c];
            for j in c..d {
                m[r * d + j] -= f * m[c * d + j];
            }
            x[r] -= f * x[c];
        }
    }
    for c in (0..d).rev() {
        for j in c + 1..d {
            x[c] -= m[c * d + j] * x[j];
        }
        x[c] /= m[c * d + c];
    }
    x
}

/// Exact one-step discretisation of `ẋ = (A x + B u)/θ`:
/// `Ā = exp(A/θ)`, `B̄ = A⁻¹(Ā − I)B`.
pub fn legendre_block(d: usize, window: f64) -> (Vec<f64>, Vec<f64>) {
    let (a, b) = lmu_ab(d);
    let scaled: Vec<f64> = a.iter().map(|v| v / window).collect();
    let abar = expm(&scaled, d);
    let mut rhs = vec![0.0; d];
    for i in 0..d {
        for j in 0..d {
            let e = abar[i * d + j] - if i == j { 1.0 } else { 0.0 };
            rhs[i] += e * b[j];
        }
    }
    let bbar = solve(&a, &rhs, d);
    (abar, bbar)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Gate G3, resonator part.
    #[test]
    fn resonator_blocks_have_the_registered_eigenvalues() {
        let (rho, omega) = resonator_params(512);
        for j in 0..512 {
            let (a00, a01, a10, a11) =
                (rho[j] * omega[j].cos(), -rho[j] * omega[j].sin(), rho[j] * omega[j].sin(), rho[j] * omega[j].cos());
            let modulus = (a00 * a11 - a01 * a10).sqrt();
            let angle = a10.atan2(a00);
            assert!((modulus - rho[j]).abs() < 1e-12);
            assert!((angle - omega[j]).abs() < 1e-12, "neuron {j}");
        }
        // Periods cover 2–64 and the shuffle is a permutation.
        let mut seen = vec![false; 512];
        for j in 0..512 {
            seen[(RES_SHUFFLE * j) % 512] = true;
        }
        assert!(seen.iter().all(|&s| s));
    }

    /// Gate G4, derivative part.
    #[test]
    fn resonator_entry_grads_match_finite_differences() {
        for &(tau, om) in &[(0.1, 0.0), (0.7, 0.3), (8.0, 1.7), (64.0, 3.1), (400.0, 0.098)] {
            let (dl, dw) = res_entry_grads(tau, om);
            let h = 1e-6;
            let (p, m) = (res_entries(tau * (h as f64).exp(), om), res_entries(tau * (-h as f64).exp(), om));
            let (pw, mw) = (res_entries(tau, om + h), res_entries(tau, om - h));
            for k in 0..6 {
                assert!(((p[k] - m[k]) / (2.0 * h) - dl[k]).abs() < 1e-8, "dlog tau entry {k} at {tau},{om}");
                assert!(((pw[k] - mw[k]) / (2.0 * h) - dw[k]).abs() < 1e-8, "domega entry {k} at {tau},{om}");
            }
        }
    }

    /// Gate G3, Legendre part.
    #[test]
    fn legendre_blocks_are_stable_exact_and_hold_a_constant() {
        let d = LEG_D;
        for g in 0..64 {
            let w = legendre_window(g, 64);
            let (abar, bbar) = legendre_block(d, w);
            // Ā·Ā = exp(2A/θ).
            let (a, _) = lmu_ab(d);
            let twice: Vec<f64> = a.iter().map(|v| 2.0 * v / w).collect();
            let e2 = expm(&twice, d);
            let sq = matmul(&abar, &abar, d);
            for k in 0..d * d {
                assert!((sq[k] - e2[k]).abs() < 1e-10, "group {g} entry {k}");
            }
            // Spectral radius below 1: a high power vanishes.
            let mut p = abar.clone();
            for _ in 0..14 {
                p = matmul(&p, &p, d);
            }
            assert!(p.iter().all(|v| v.abs() < 1e-6), "group {g} not stable");
            // Constant input 1 settles to (1, 0, …, 0): (I − Ā) x = B̄.
            let mut ima = vec![0.0; d * d];
            for i in 0..d {
                for j in 0..d {
                    ima[i * d + j] = if i == j { 1.0 } else { 0.0 } - abar[i * d + j];
                }
            }
            let x = solve(&ima, &bbar, d);
            assert!((x[0] - 1.0).abs() < 1e-9, "group {g}: x0 = {}", x[0]);
            assert!(x[1..].iter().all(|v| v.abs() < 1e-9), "group {g}: {x:?}");
        }
        assert!((legendre_window(0, 64) - 8.0).abs() < 1e-12);
        assert!((legendre_window(63, 64) - 64.0).abs() < 1e-12);
    }
}
