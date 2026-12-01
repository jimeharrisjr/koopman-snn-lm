//! Plain-Rust GRU inference for the measured-energy comparison, so the GRU
//! and the SNN run under the same compiler with no framework around either.
//! Gate order and equations are PyTorch's `nn.GRU`:
//!
//! ```text
//! r = σ(W_ir x + b_ir + W_hr h + b_hr)      z = σ(W_iz x + b_iz + W_hz h + b_hz)
//! n = tanh(W_in x + b_in + r ⊙ (W_hn h + b_hn))
//! h' = (1 − z) ⊙ n + z ⊙ h                  logits = W_o h' + b_o
//! ```
//!
//! The input is one-hot, so `W_i x` is one column of `W_i`.
//! Weight file (from `baselines/gru_export.py`): little-endian f64 —
//! weight_ih (3H×27), weight_hh (3H×H), bias_ih, bias_hh, out.weight (27×H),
//! out.bias — all row-major.

use crate::corpus::V;

macro_rules! gru_impl {
    ($name:ident, $t:ty) => {
        pub struct $name {
            pub h: usize,
            /// Input columns: wi[c * 3H + g] (transposed for one-hot lookup),
            /// with bias_ih already added.
            wi: Vec<$t>,
            whh: Vec<$t>,
            bhh: Vec<$t>,
            wo: Vec<$t>,
            bo: Vec<$t>,
            state: Vec<$t>,
            pre: Vec<$t>,
        }
        impl $name {
            pub fn load(path: &str, h: usize) -> std::io::Result<Self> {
                let bytes = std::fs::read(path)?;
                let want = 3 * h * V + 3 * h * h + 6 * h + V * h + V;
                if bytes.len() != want * 8 {
                    return Err(std::io::Error::other(format!(
                        "{path}: {} bytes, expected {}", bytes.len(), want * 8
                    )));
                }
                let all: Vec<f64> = bytes
                    .chunks_exact(8)
                    .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
                    .collect();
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
                Ok(Self {
                    h,
                    wi,
                    whh: whh.iter().map(|&x| x as $t).collect(),
                    bhh: bhh.iter().map(|&x| x as $t).collect(),
                    wo: wo.iter().map(|&x| x as $t).collect(),
                    bo: bo.iter().map(|&x| x as $t).collect(),
                    state: vec![0.0; h],
                    pre: vec![0.0; 3 * h],
                })
            }

            /// Advance one character and write the next-character logits.
            #[inline]
            pub fn step(&mut self, ch: u8, logits: &mut [f64; V]) {
                let h = self.h;
                for g in 0..3 * h {
                    let row = &self.whh[g * h..(g + 1) * h];
                    let mut acc = self.bhh[g];
                    for k in 0..h {
                        acc += row[k] * self.state[k];
                    }
                    self.pre[g] = acc;
                }
                let x = &self.wi[ch as usize * 3 * h..(ch as usize + 1) * 3 * h];
                for j in 0..h {
                    let r = 1.0 / (1.0 + (-(x[j] + self.pre[j])).exp());
                    let z = 1.0 / (1.0 + (-(x[h + j] + self.pre[h + j])).exp());
                    let n = (x[2 * h + j] + r * self.pre[2 * h + j]).tanh();
                    self.state[j] = (1.0 - z) * n + z * self.state[j];
                }
                for c in 0..V {
                    let row = &self.wo[c * h..(c + 1) * h];
                    let mut acc = self.bo[c];
                    for k in 0..h {
                        acc += row[k] * self.state[k];
                    }
                    logits[c] = acc as f64;
                }
            }
        }
    };
}

gru_impl!(Gru64, f64);
gru_impl!(Gru32, f32);
