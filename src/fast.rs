//! Lean inference paths for the measured-energy comparison
//! (docs/23-f32-energy-preregistration.md): the adopted LIF layer and the
//! GRU, each in f32 and f64, written so the compiler can use NEON.
//!
//! - Weights are contiguous per use: one column of `wrec` per presynaptic
//!   spike, one row of `whh` per gate.
//! - Dot products keep eight running sums, which lets a reduction
//!   vectorize without reordering licence from the compiler.
//! - Products are fused (`mul_add`), which aarch64 has as one instruction.
//!
//! The SNN here does not step `kdmd_snn::Network`. It applies the same
//! per-neuron operator, input, recurrence and reset with a different
//! summation order and precision, so it is gated on score, not on
//! identical spikes.

use crate::corpus::V;
use crate::snn::Model;

macro_rules! fast_impl {
    ($snn:ident, $gru:ident, $t:ty) => {
        #[inline]
        fn dot(a: &[$t], b: &[$t]) -> $t {
            let mut acc = [0.0 as $t; 16];
            let (ca, cb) = (a.chunks_exact(16), b.chunks_exact(16));
            let (ra, rb) = (ca.remainder(), cb.remainder());
            for (x, y) in ca.zip(cb) {
                for l in 0..16 {
                    acc[l] = x[l].mul_add(y[l], acc[l]);
                }
            }
            let mut s = 0.0 as $t;
            for l in 0..16 {
                s += acc[l];
            }
            for (x, y) in ra.iter().zip(rb) {
                s = x.mul_add(*y, s);
            }
            s
        }

        pub struct $snn {
            n: usize,
            codes: Vec<Vec<u32>>,
            win: Vec<$t>,
            wrec: Vec<$t>,
            a00: Vec<$t>,
            a01: Vec<$t>,
            a11: Vec<$t>,
            c0: Vec<$t>,
            c1: Vec<$t>,
            theta: $t,
            r: Vec<$t>,
            b: [$t; V],
            v: Vec<$t>,
            i: Vec<$t>,
            drive: Vec<$t>,
            prev: Vec<u32>,
            out: Vec<u32>,
        }
        impl $snn {
            pub fn from_model(m: &Model) -> Self {
                assert!(m.spec.is_lif() && m.cfg.k == 0 && !m.wrec.is_empty());
                assert!(m.a10.iter().all(|&x| x == 0.0));
                let c = |x: &[f64]| x.iter().map(|&y| y as $t).collect::<Vec<$t>>();
                let n = m.cfg.n;
                let mut b = [0.0 as $t; V];
                for k in 0..V {
                    b[k] = m.b[k] as $t;
                }
                Self {
                    n,
                    codes: m.codes.clone(),
                    win: c(&m.win),
                    wrec: c(&m.wrec),
                    a00: c(&m.a00),
                    a01: c(&m.a01),
                    a11: c(&m.a11),
                    c0: c(&m.c0),
                    c1: c(&m.c1),
                    theta: m.theta as $t,
                    r: c(&m.r),
                    b,
                    v: vec![0.0; n],
                    i: vec![0.0; n],
                    drive: vec![0.0; n],
                    prev: Vec::new(),
                    out: Vec::new(),
                }
            }

            /// Advance one character, write the next-character logits and
            /// return the number of spikes.
            #[inline]
            pub fn step(&mut self, ch: u8, logits: &mut [f64; V]) -> usize {
                let n = self.n;
                self.drive.fill(0.0);
                for &j in &self.codes[ch as usize] {
                    let col = &self.win[j as usize * n..(j as usize + 1) * n];
                    for (d, w) in self.drive.iter_mut().zip(col) {
                        *d += *w;
                    }
                }
                for &j in &self.prev {
                    let col = &self.wrec[j as usize * n..(j as usize + 1) * n];
                    for (d, w) in self.drive.iter_mut().zip(col) {
                        *d += *w;
                    }
                }
                for j in 0..n {
                    let (v, i, d) = (self.v[j], self.i[j], self.drive[j]);
                    self.v[j] = self.a00[j].mul_add(v, self.a01[j].mul_add(i, self.c0[j] * d));
                    self.i[j] = self.a11[j].mul_add(i, self.c1[j] * d);
                }
                self.out.clear();
                for j in 0..n {
                    if self.v[j] >= self.theta {
                        self.v[j] -= self.theta;
                        self.out.push(j as u32);
                    }
                }
                let mut acc = self.b;
                for &j in &self.out {
                    let row = &self.r[j as usize * V..(j as usize + 1) * V];
                    for k in 0..V {
                        acc[k] += row[k];
                    }
                }
                for k in 0..V {
                    logits[k] = acc[k] as f64;
                }
                std::mem::swap(&mut self.prev, &mut self.out);
                self.prev.len()
            }
        }

        /// GRU with PyTorch's equations (see `crate::gru`), same weight file.
        pub struct $gru {
            h: usize,
            wi: Vec<$t>,
            whh: Vec<$t>,
            bhh: Vec<$t>,
            wo: Vec<$t>,
            bo: Vec<$t>,
            state: Vec<$t>,
            pre: Vec<$t>,
        }
        impl $gru {
            pub fn load(path: &str, h: usize) -> std::io::Result<Self> {
                let bytes = std::fs::read(path)?;
                let want = 3 * h * V + 3 * h * h + 6 * h + V * h + V;
                if bytes.len() != want * 8 {
                    return Err(std::io::Error::other(format!(
                        "{path}: {} bytes, expected {}", bytes.len(), want * 8
                    )));
                }
                let all: Vec<f64> =
                    bytes.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect();
                let (wih, rest) = all.split_at(3 * h * V);
                let (whh, rest) = rest.split_at(3 * h * h);
                let (bih, rest) = rest.split_at(3 * h);
                let (bhh, rest) = rest.split_at(3 * h);
                let (wo, bo) = rest.split_at(V * h);
                let mut wi = vec![0.0 as $t; V * 3 * h];
                for c in 0..V {
                    for g in 0..3 * h {
                        wi[c * 3 * h + g] = (wih[g * V + c] + bih[g]) as $t;
                    }
                }
                let c = |x: &[f64]| x.iter().map(|&y| y as $t).collect::<Vec<$t>>();
                Ok(Self { h, wi, whh: c(whh), bhh: c(bhh), wo: c(wo), bo: c(bo), state: vec![0.0; h], pre: vec![0.0; 3 * h] })
            }

            #[inline]
            pub fn step(&mut self, ch: u8, logits: &mut [f64; V]) {
                let h = self.h;
                for g in 0..3 * h {
                    self.pre[g] = self.bhh[g] + dot(&self.whh[g * h..(g + 1) * h], &self.state);
                }
                let x = &self.wi[ch as usize * 3 * h..(ch as usize + 1) * 3 * h];
                for j in 0..h {
                    let r = 1.0 / (1.0 + (-(x[j] + self.pre[j])).exp());
                    let z = 1.0 / (1.0 + (-(x[h + j] + self.pre[h + j])).exp());
                    let n = (x[2 * h + j] + r * self.pre[2 * h + j]).tanh();
                    self.state[j] = (1.0 - z) * n + z * self.state[j];
                }
                for c in 0..V {
                    logits[c] = (self.bo[c] + dot(&self.wo[c * h..(c + 1) * h], &self.state)) as f64;
                }
            }
        }
    };
}

pub mod f32p {
    use super::*;
    fast_impl!(Snn, Gru, f32);
}
pub mod f64p {
    use super::*;
    fast_impl!(Snn, Gru, f64);
}
