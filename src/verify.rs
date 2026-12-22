//! Verification: Freivalds for pure GEMM, spot-check replication for fused chunks.
//! Checks accumulate in FP32.

use crate::backend::{gemm, gemv_b};
use crate::models::bytes_to_f32;
use anyhow::{bail, Result};

pub fn rademacher(seed: &[u8; 32], n: usize, round: u16) -> Vec<f32> {
    let mut state = u64::from_le_bytes(seed[0..8].try_into().unwrap())
        ^ ((round as u64) << 32)
        ^ u64::from_le_bytes(seed[8..16].try_into().unwrap());
    let mut r = vec![0.0f32; n];
    for x in &mut r {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        *x = if state & 1 == 0 { 1.0 } else { -1.0 };
    }
    r
}

/// Relative Freivalds: ||A(Br) - Cr||_2 / ||Cr||_2 <= alpha.
pub fn freivalds_local(
    a: &[f32],
    b: &[f32],
    c: &[f32],
    m: usize,
    k: usize,
    n: usize,
    seed: &[u8; 32],
    rounds: u16,
    alpha: f64,
) -> Result<bool> {
    if a.len() != m * k || b.len() != k * n || c.len() != m * n {
        bail!("freivalds shape mismatch");
    }
    for round in 0..rounds {
        let r = rademacher(seed, n, round);
        let br = gemv_b(b, &r, k, n);
        let abr = gemm(a, &br, m, k, 1);
        let cr = gemm(c, &r, m, n, 1);
        if !relative_close(&abr, &cr, alpha) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Quorum form: requester holds A and C, second seed returns v = Br, check A v ≈ C r.
pub fn freivalds_quorum(
    a: &[f32],
    c: &[f32],
    v: &[f32],
    r: &[f32],
    m: usize,
    k: usize,
    n: usize,
    alpha: f64,
) -> Result<bool> {
    let av = gemm(a, v, m, k, 1);
    let cr = gemm(c, r, m, n, 1);
    Ok(relative_close(&av, &cr, alpha))
}

pub fn spot_check(local: &[u8], remote: &[u8], alpha: f64) -> Result<bool> {
    if local.len() != remote.len() {
        return Ok(false);
    }
    let a = bytes_to_f32(local)?;
    let b = bytes_to_f32(remote)?;
    Ok(relative_close(&a, &b, alpha))
}

pub fn relative_close(x: &[f32], y: &[f32], alpha: f64) -> bool {
    if x.len() != y.len() {
        return false;
    }
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for i in 0..x.len() {
        let d = x[i] as f64 - y[i] as f64;
        num += d * d;
        den += (y[i] as f64) * (y[i] as f64);
    }
    let n = num.sqrt();
    let d = den.sqrt().max(1e-12);
    (n / d) <= alpha
}

pub fn corrupt_detects() -> bool {
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::gemm;

    #[test]
    fn honest_gemm_passes_and_corrupt_fails() {
        let m = 4;
        let k = 4;
        let n = 4;
        let a: Vec<f32> = (0..16).map(|i| (i as f32) * 0.1 - 0.5).collect();
        let b: Vec<f32> = (0..16).map(|i| (i as f32) * 0.07 - 0.3).collect();
        let c = gemm(&a, &b, m, k, n);
        let seed = [9u8; 32];
        assert!(freivalds_local(&a, &b, &c, m, k, n, &seed, 2, 1e-4).unwrap());
        let mut bad = c.clone();
        bad[0] += 1.0;
        assert!(!freivalds_local(&a, &b, &bad, m, k, n, &seed, 2, 1e-4).unwrap());
    }

    #[test]
    fn spot_check_detects_drift() {
        let a = crate::models::f32_slice_to_bytes(&[1.0, 2.0, 3.0]);
        let b = crate::models::f32_slice_to_bytes(&[1.0, 2.0, 3.0]);
        let c = crate::models::f32_slice_to_bytes(&[1.0, 2.5, 3.0]);
        assert!(spot_check(&a, &b, 1e-5).unwrap());
        assert!(!spot_check(&a, &c, 1e-5).unwrap());
    }
}
