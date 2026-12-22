//! CPU tensor runtime for fixture models and pure GEMM. GGUF forward pass is optional via llama.cpp.

use crate::allowlist::*;
use crate::models::{bytes_to_f32, f32_slice_to_bytes, layer_weight_count, ArchConfig, ModelManifest};
use anyhow::{bail, Result};

#[derive(Clone, Debug)]
pub struct TensorOut {
    pub dtype: u8,
    pub shape: Vec<u32>,
    pub data: Vec<u8>,
}

pub fn execute(
    manifest: &ModelManifest,
    weights: &[f32],
    opcode: u8,
    layer_start: u16,
    layer_end: u16,
    shape: &[u32],
    input: &[u8],
) -> Result<TensorOut> {
    match opcode {
        OPCODE_GEMM => gemm_op(weights, shape, input),
        OPCODE_FUSED_STACK | OPCODE_PREFILL | OPCODE_EMBED | OPCODE_SCORE | OPCODE_ATTENTION
        | OPCODE_NORM | OPCODE_ACTIVATION | OPCODE_ELEMENTWISE => {
            fused_op(manifest, weights, opcode, layer_start, layer_end, shape, input)
        }
        _ => bail!("opcode {opcode} rejected"),
    }
}

fn gemm_op(weights: &[f32], shape: &[u32], input: &[u8]) -> Result<TensorOut> {
    // shape = [M, K, N]; input is A (M*K f32) and optionally unused; B is the first K*N weights.
    if shape.len() != 3 {
        bail!("GEMM shape must be [M,K,N]");
    }
    let m = shape[0] as usize;
    let k = shape[1] as usize;
    let n = shape[2] as usize;
    let a = bytes_to_f32(input)?;
    if a.len() != m * k {
        bail!("GEMM A length {} != M*K {}", a.len(), m * k);
    }
    if weights.len() < k * n {
        bail!("stored weights too small for GEMM B");
    }
    let b = &weights[..k * n];
    let c = gemm(&a, b, m, k, n);
    Ok(TensorOut {
        dtype: 0,
        shape: vec![m as u32, n as u32],
        data: f32_slice_to_bytes(&c),
    })
}

pub fn gemm(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; m * n];
    for i in 0..m {
        for p in 0..k {
            let av = a[i * k + p];
            for j in 0..n {
                c[i * n + j] += av * b[p * n + j];
            }
        }
    }
    c
}

pub fn gemv_b(b: &[f32], r: &[f32], k: usize, n: usize) -> Vec<f32> {
    // v = B r, B is KxN, r is N
    let mut v = vec![0.0f32; k];
    for p in 0..k {
        let mut s = 0.0f32;
        for j in 0..n {
            s += b[p * n + j] * r[j];
        }
        v[p] = s;
    }
    v
}

fn fused_op(
    manifest: &ModelManifest,
    weights: &[f32],
    opcode: u8,
    layer_start: u16,
    layer_end: u16,
    shape: &[u32],
    input: &[u8],
) -> Result<TensorOut> {
    let arch = &manifest.architecture;
    if manifest.architecture_id != "torrentai.fixture.v1" {
        bail!(
            "built-in runtime executes torrentai.fixture.v1; GGUF layer execution needs the optional llama.cpp backend"
        );
    }
    let tokens = decode_tokens(input, shape)?;
    let hidden = run_stack(arch, weights, &tokens, layer_start, layer_end)?;
    match opcode {
        OPCODE_EMBED => {
            let d = arch.hidden_size as usize;
            let mut pooled = vec![0.0f32; d];
            let rows = hidden.len() / d;
            if rows == 0 {
                bail!("empty embed");
            }
            for r in 0..rows {
                for j in 0..d {
                    pooled[j] += hidden[r * d + j];
                }
            }
            for x in &mut pooled {
                *x /= rows as f32;
            }
            Ok(TensorOut {
                dtype: 0,
                shape: vec![d as u32],
                data: f32_slice_to_bytes(&pooled),
            })
        }
        OPCODE_SCORE => {
            let d = arch.hidden_size as usize;
            let rows = hidden.len() / d;
            let mut scores = vec![0.0f32; rows];
            for r in 0..rows {
                let mut s = 0.0f32;
                for j in 0..d {
                    s += hidden[r * d + j];
                }
                scores[r] = s;
            }
            Ok(TensorOut {
                dtype: 0,
                shape: vec![rows as u32],
                data: f32_slice_to_bytes(&scores),
            })
        }
        _ => Ok(TensorOut {
            dtype: 0,
            shape: vec![(hidden.len() / arch.hidden_size as usize) as u32, arch.hidden_size],
            data: f32_slice_to_bytes(&hidden),
        }),
    }
}

fn decode_tokens(input: &[u8], shape: &[u32]) -> Result<Vec<u32>> {
    if input.len() % 4 != 0 {
        bail!("token input must be u32 le");
    }
    let mut toks: Vec<u32> = input
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    if !shape.is_empty() {
        let expect: usize = shape.iter().map(|x| *x as usize).product();
        if expect != 0 && toks.len() != expect && shape.len() == 1 {
            // shape may be [seq]
        }
        let _ = expect;
    }
    if toks.is_empty() {
        toks.push(1);
    }
    Ok(toks)
}

pub fn run_stack(
    arch: &ArchConfig,
    weights: &[f32],
    tokens: &[u32],
    layer_start: u16,
    layer_end: u16,
) -> Result<Vec<f32>> {
    let d = arch.hidden_size as usize;
    let v = arch.vocab_size as usize;
    let embed_n = v * d;
    if weights.len() < embed_n {
        bail!("weights missing embedding");
    }
    let mut h = vec![0.0f32; tokens.len() * d];
    for (t, tok) in tokens.iter().enumerate() {
        let id = (*tok as usize) % v;
        h[t * d..(t + 1) * d].copy_from_slice(&weights[id * d..(id + 1) * d]);
    }
    let per = layer_weight_count(arch);
    let start = layer_start as usize;
    let end = (layer_end as usize).min(arch.n_layers as usize);
    for layer in start..end {
        let off = embed_n + layer * per;
        if weights.len() < off + per {
            bail!("weights missing layer {layer}");
        }
        h = transformer_layer(arch, &weights[off..off + per], &h, tokens.len())?;
    }
    Ok(h)
}

fn transformer_layer(arch: &ArchConfig, w: &[f32], h: &[f32], seq: usize) -> Result<Vec<f32>> {
    let d = arch.hidden_size as usize;
    let f = arch.ffn_size as usize;
    let heads = arch.n_heads as usize;
    let hd = d / heads;
    let mut o = 0usize;
    let rms1 = &w[o..o + d];
    o += d;
    let wq = &w[o..o + d * d];
    o += d * d;
    let wk = &w[o..o + d * d];
    o += d * d;
    let wv = &w[o..o + d * d];
    o += d * d;
    let wo = &w[o..o + d * d];
    o += d * d;
    let rms2 = &w[o..o + d];
    o += d;
    let up = &w[o..o + d * f];
    o += d * f;
    let gate = &w[o..o + d * f];
    o += d * f;
    let down = &w[o..o + f * d];

    let mut x = h.to_vec();
    for t in 0..seq {
        rmsnorm(&mut x[t * d..(t + 1) * d], rms1);
    }
    let q = project_seq(&x, wq, seq, d, d);
    let k = project_seq(&x, wk, seq, d, d);
    let v = project_seq(&x, wv, seq, d, d);
    let mut attn = vec![0.0f32; seq * d];
    let scale = 1.0 / (hd as f32).sqrt();
    for head in 0..heads {
        for i in 0..seq {
            let mut scores = vec![0.0f32; seq];
            for j in 0..seq {
                let mut s = 0.0f32;
                for t in 0..hd {
                    s += q[i * d + head * hd + t] * k[j * d + head * hd + t];
                }
                scores[j] = s * scale;
            }
            softmax(&mut scores);
            for t in 0..hd {
                let mut s = 0.0f32;
                for j in 0..seq {
                    s += scores[j] * v[j * d + head * hd + t];
                }
                attn[i * d + head * hd + t] = s;
            }
        }
    }
    let proj = project_seq(&attn, wo, seq, d, d);
    let mut y = h.to_vec();
    for i in 0..y.len() {
        y[i] += proj[i];
    }
    let mut z = y.clone();
    for t in 0..seq {
        rmsnorm(&mut z[t * d..(t + 1) * d], rms2);
    }
    let upv = project_seq(&z, up, seq, d, f);
    let gatev = project_seq(&z, gate, seq, d, f);
    let mut ff = vec![0.0f32; seq * f];
    for i in 0..ff.len() {
        ff[i] = silu(gatev[i]) * upv[i];
    }
    let downv = project_seq(&ff, down, seq, f, d);
    for i in 0..y.len() {
        y[i] += downv[i];
    }
    Ok(y)
}

fn project_seq(x: &[f32], w: &[f32], seq: usize, din: usize, dout: usize) -> Vec<f32> {
    gemm(x, w, seq, din, dout)
}

fn rmsnorm(x: &mut [f32], w: &[f32]) {
    let mut ss = 0.0f32;
    for v in x.iter() {
        ss += v * v;
    }
    let inv = 1.0 / (ss / x.len() as f32 + 1e-5).sqrt();
    for i in 0..x.len() {
        x[i] = x[i] * inv * (1.0 + w[i]);
    }
}

fn softmax(x: &mut [f32]) {
    let m = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut s = 0.0f32;
    for v in x.iter_mut() {
        *v = (*v - m).exp();
        s += *v;
    }
    for v in x.iter_mut() {
        *v /= s;
    }
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

pub fn estimate_flops(opcode: u8, shape: &[u32], layers: u16, hidden: u32) -> f64 {
    match opcode {
        OPCODE_GEMM if shape.len() == 3 => {
            2.0 * shape[0] as f64 * shape[1] as f64 * shape[2] as f64
        }
        _ => {
            let tokens = shape.first().copied().unwrap_or(1) as f64;
            let d = hidden as f64;
            24.0 * d * d * layers.max(1) as f64 * tokens
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::write_fixture_model;
    use std::env;
    use std::fs;

    #[test]
    fn gemm_matches_hand_product() {
        let a = vec![1.0, 2.0, 3.0, 4.0]; // 2x2
        let b = vec![5.0, 6.0, 7.0, 8.0];
        let c = gemm(&a, &b, 2, 2, 2);
        assert_eq!(c, vec![19.0, 22.0, 43.0, 50.0]);
    }

    #[test]
    fn fixture_prefill_is_deterministic() {
        let dir = env::temp_dir().join(format!("tai-be-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let m = write_fixture_model(&dir).unwrap();
        let (_m, w) = crate::models::load_fixture_weights(&dir).unwrap();
        let mut input = Vec::new();
        for t in [1u32, 2, 3] {
            input.extend_from_slice(&t.to_le_bytes());
        }
        let a = execute(&m, &w, OPCODE_PREFILL, 0, 2, &[3], &input).unwrap();
        let b = execute(&m, &w, OPCODE_PREFILL, 0, 2, &[3], &input).unwrap();
        assert_eq!(a.data, b.data);
        let _ = fs::remove_dir_all(&dir);
    }
}
