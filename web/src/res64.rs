//! res64 (ResCNN(64) in scoring/nets.py) on one 10x10 board: a SAME 3x3 conv 4->64 with ReLU, 4 residual
//! blocks (conv-ReLU, conv, add, ReLU), max and mean pooling, Dense 128->32 ReLU, Dense 32->1.
//! Weights: web/res64.f32, written by scoring/export_res64.py in that order (Flax layouts).

use std::sync::OnceLock;

const C: usize = 64;

fn weights() -> &'static [f32] {
    static W: OnceLock<Vec<f32>> = OnceLock::new();
    W.get_or_init(|| include_bytes!("../res64.f32").chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect())
}

/// Takes `n` floats off the front of `w`.
fn take<'a>(w: &mut &'a [f32], n: usize) -> &'a [f32] {
    let (a, rest) = w.split_at(n);
    *w = rest;
    a
}

/// SAME 3x3 conv with the next kernel (HWIO) and bias of `w`; x and the result are cell-major (HWC).
fn conv(x: &[f32], cin: usize, w: &mut &[f32], relu: bool) -> Vec<f32> {
    let (k, b) = (take(w, 9 * cin * C), take(w, C));
    let mut out = vec![0f32; 100 * C];
    for (cell, o) in out.chunks_exact_mut(C).enumerate() {
        let (r, c) = (cell / 10, cell % 10);
        for (tap, kk) in k.chunks_exact(cin * C).enumerate() {
            let (rr, cc) = (r + tap / 3, c + tap % 3); // one more than the input cell's row and column
            if rr == 0 || rr > 10 || cc == 0 || cc > 10 {
                continue; // zero padding
            }
            let xi = &x[((rr - 1) * 10 + cc - 1) * cin..][..cin];
            for (&v, krow) in xi.iter().zip(kk.chunks_exact(C)) {
                if v != 0.0 {
                    o.iter_mut().zip(krow).for_each(|(a, &kv)| *a += v * kv);
                }
            }
        }
        for (a, &bv) in o.iter_mut().zip(b) {
            *a = if relu { (*a + bv).max(0.0) } else { *a + bv };
        }
    }
    out
}

/// The net's logit; planes as `crate::planes` builds them.
pub fn logit(planes: &[f32; 400]) -> f32 {
    let mut w = weights();
    let mut h = conv(planes, 4, &mut w, true);
    for _ in 0..4 {
        let y = conv(&h, C, &mut w, true);
        let t = conv(&y, C, &mut w, false);
        h.iter_mut().zip(t).for_each(|(a, b)| *a = (*a + b).max(0.0));
    }
    let mut feat = [0f32; 2 * C];
    for ch in 0..C {
        let col = h.iter().skip(ch).step_by(C);
        feat[ch] = col.clone().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
        feat[C + ch] = col.sum::<f32>() / 100.0;
    }
    let (d0, b0, d1, b1) = (take(&mut w, 2 * C * 32), take(&mut w, 32), take(&mut w, 32), take(&mut w, 1));
    debug_assert!(w.is_empty());
    let hid = (0..32).map(|j| (b0[j] + feat.iter().enumerate().map(|(i, &f)| f * d0[i * 32 + j]).sum::<f32>()).max(0.0));
    b1[0] + hid.zip(d1).map(|(a, &b)| a * b).sum::<f32>()
}
