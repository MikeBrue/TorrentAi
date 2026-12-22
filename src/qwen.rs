//! Qwen3 forward pass over a stored GGUF. Layer ranges run from the local file.
//! Weights stay quantized; each matmul expands one output row at a time.

use crate::allowlist::*;
use crate::backend::TensorOut;
use crate::gguf::GgufFile;
use crate::models::{f32_slice_to_bytes, ModelManifest};
use crate::quant::dequant_row;
use anyhow::{bail, Result};
use std::collections::HashMap;
use std::path::Path;

struct Tensor {
    dims: Vec<u64>,
    ggml_type: u32,
    data: Vec<u8>,
}

pub struct QwenModel {
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub ffn: usize,
    pub vocab: usize,
    pub rope_base: f32,
    pub eps: f32,
    tensors: HashMap<String, Tensor>,
    use_gpu: bool,
    reserved_mb: u32,
    weight_bytes: u64,
}

impl QwenModel {
    pub fn load(path: &Path) -> Result<Self> {
        Self::load_with_gpu(path, false)
    }

    pub fn weight_bytes(&self) -> u64 {
        self.weight_bytes
    }

    pub fn enable_gpu(&mut self, reserved_mb: u32) {
        let need_mb = self.weight_bytes.div_ceil(1024 * 1024) as u32;
        self.reserved_mb = reserved_mb;
        self.use_gpu = reserved_mb > 0 && need_mb <= reserved_mb && crate::gpu::cuda_ready();
    }

    pub fn load_with_gpu(path: &Path, want_gpu: bool) -> Result<Self> {
        let g = GgufFile::open(path)?;
        if g.arch() != "qwen3" {
            bail!("GGUF architecture {} is not qwen3", g.arch());
        }
        let hidden = g.meta_u32("qwen3.embedding_length").unwrap_or(0) as usize;
        let layers = g.meta_u32("qwen3.block_count").unwrap_or(0) as usize;
        let heads = g.meta_u32("qwen3.attention.head_count").unwrap_or(0) as usize;
        let kv_heads = g
            .meta_u32("qwen3.attention.head_count_kv")
            .unwrap_or(heads as u32) as usize;
        let head_dim = g
            .meta_u32("qwen3.attention.key_length")
            .unwrap_or(if heads == 0 { 0 } else { (hidden / heads) as u32 }) as usize;
        let ffn = g.meta_u32("qwen3.feed_forward_length").unwrap_or(0) as usize;
        let vocab = g
            .tensor("token_embd.weight")
            .and_then(|t| t.dims.get(1).copied())
            .or_else(|| g.meta_u32("qwen3.vocab_size").map(|v| v as u64))
            .unwrap_or(0) as usize;
        if hidden == 0 || layers == 0 || heads == 0 || head_dim == 0 || ffn == 0 || vocab == 0 {
            bail!("qwen3 GGUF is missing architecture fields");
        }
        let mut tensors = HashMap::new();
        let mut weight_bytes = 0u64;
        for t in &g.tensors {
            let data = g.read_tensor_bytes(t)?;
            weight_bytes += data.len() as u64;
            tensors.insert(
                t.name.clone(),
                Tensor {
                    dims: t.dims.clone(),
                    ggml_type: t.ggml_type,
                    data,
                },
            );
        }
        let mut model = Self {
            hidden,
            layers,
            heads,
            kv_heads,
            head_dim,
            ffn,
            vocab,
            rope_base: g.meta_f32("qwen3.rope.freq_base").unwrap_or(1_000_000.0),
            eps: g
                .meta_f32("qwen3.attention.layer_norm_rms_epsilon")
                .unwrap_or(1e-6),
            tensors,
            use_gpu: false,
            reserved_mb: 0,
            weight_bytes,
        };
        if want_gpu {
            model.enable_gpu(u32::MAX);
        }
        Ok(model)
    }

    fn tensor(&self, name: &str) -> Result<&Tensor> {
        self.tensors
            .get(name)
            .ok_or_else(|| anyhow::anyhow!("missing tensor {name}"))
    }

    fn row(&self, t: &Tensor, index: usize, n: usize, out: &mut [f32]) -> Result<()> {
        let row_bytes = crate::quant::type_bytes(t.ggml_type, n as u64)? as usize;
        let start = index * row_bytes;
        let end = start + row_bytes;
        if end > t.data.len() {
            bail!("tensor row {index} is past the stored bytes");
        }
        dequant_row(t.ggml_type, &t.data[start..end], n, out)
    }

    /// y[o] = dot(x, W[o]), W stored with innermost dim = input width.
    fn matvec(&self, name: &str, x: &[f32], out: &mut [f32]) -> Result<()> {
        let t = self.tensor(name)?;
        let n_in = *t.dims.first().unwrap_or(&0) as usize;
        let n_out = if t.dims.len() > 1 {
            t.dims[1] as usize
        } else {
            1
        };
        if x.len() != n_in || out.len() != n_out {
            bail!(
                "{name} matvec shape x={} out={} weight {}x{}",
                x.len(),
                out.len(),
                n_in,
                n_out
            );
        }
        // GPU path runs the same row dot when NodeMon reserved usable VRAM and CUDA is present.
        if self.use_gpu {
            let row_bytes = crate::quant::type_bytes(t.ggml_type, n_in as u64)? as usize;
            if crate::gpu::gemv_cuda(
                t.ggml_type,
                &t.data,
                n_in,
                n_out,
                row_bytes,
                x,
                out,
                self.reserved_mb,
            )
            .is_ok()
            {
                return Ok(());
            }
        }
        let mut row = vec![0f32; n_in];
        for o in 0..n_out {
            self.row(t, o, n_in, &mut row)?;
            let mut s = 0.0f32;
            for i in 0..n_in {
                s += row[i] * x[i];
            }
            out[o] = s;
        }
        Ok(())
    }

    fn embed_token(&self, tok: u32, out: &mut [f32]) -> Result<()> {
        let t = self.tensor("token_embd.weight")?;
        let n = self.hidden;
        let id = (tok as usize) % self.vocab;
        self.row(t, id, n, out)
    }

    fn norm_weight(&self, name: &str) -> Result<Vec<f32>> {
        let t = self.tensor(name)?;
        let n = t.elements_len();
        let mut out = vec![0f32; n];
        // Norm weights are 1-D and stored as one row.
        let row_bytes = crate::quant::type_bytes(t.ggml_type, n as u64)? as usize;
        if row_bytes > t.data.len() {
            bail!("short norm {name}");
        }
        dequant_row(t.ggml_type, &t.data[..row_bytes], n, &mut out)?;
        Ok(out)
    }
}

impl Tensor {
    fn elements_len(&self) -> usize {
        self.dims.iter().product::<u64>().max(1) as usize
    }
}

pub fn execute_qwen(
    model: &QwenModel,
    manifest: &ModelManifest,
    opcode: u8,
    layer_start: u16,
    layer_end: u16,
    shape: &[u32],
    input: &[u8],
) -> Result<TensorOut> {
    let _ = manifest;
    let tokens = decode_tokens(input)?;
    let hidden = run_layers(model, &tokens, layer_start, layer_end)?;
    let d = model.hidden;
    match opcode {
        OPCODE_EMBED => {
            let rows = hidden.len() / d;
            if rows == 0 {
                bail!("empty embed");
            }
            let mut pooled = vec![0.0f32; d];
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
        OPCODE_GEMM => bail!("GEMM uses stored fixture weights, not a Qwen layer range"),
        _ => {
            let _ = shape;
            Ok(TensorOut {
                dtype: 0,
                shape: vec![(hidden.len() / d) as u32, d as u32],
                data: f32_slice_to_bytes(&hidden),
            })
        }
    }
}

fn decode_tokens(input: &[u8]) -> Result<Vec<u32>> {
    if input.len() % 4 != 0 {
        bail!("token input must be u32 le");
    }
    let mut toks: Vec<u32> = input
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    if toks.is_empty() {
        toks.push(1);
    }
    Ok(toks)
}

pub fn run_layers(model: &QwenModel, tokens: &[u32], layer_start: u16, layer_end: u16) -> Result<Vec<f32>> {
    let d = model.hidden;
    let seq = tokens.len();
    let mut h = vec![0.0f32; seq * d];
    // Work units carry token ids. The named layer range is applied after the
    // embedding lookup, matching the fixture runtime's range rule.
    for (t, tok) in tokens.iter().enumerate() {
        model.embed_token(*tok, &mut h[t * d..(t + 1) * d])?;
    }
    let end = (layer_end as usize).min(model.layers);
    let start = (layer_start as usize).min(end);
    for layer in start..end {
        h = layer_forward(model, layer, &h, seq)?;
    }
    if start == 0 && end == model.layers {
        let w = model.norm_weight("output_norm.weight")?;
        for t in 0..seq {
            rmsnorm(&mut h[t * d..(t + 1) * d], &w, model.eps);
        }
    }
    Ok(h)
}

/// Run a layer range on an activation tensor already in hidden space.
pub fn run_layers_from_hidden(
    model: &QwenModel,
    hidden_in: &[f32],
    seq: usize,
    layer_start: u16,
    layer_end: u16,
) -> Result<Vec<f32>> {
    let d = model.hidden;
    if hidden_in.len() != seq * d {
        bail!("hidden state length mismatch");
    }
    let mut h = hidden_in.to_vec();
    let end = (layer_end as usize).min(model.layers);
    for layer in layer_start as usize..end {
        h = layer_forward(model, layer, &h, seq)?;
    }
    Ok(h)
}

fn layer_forward(model: &QwenModel, layer: usize, h: &[f32], seq: usize) -> Result<Vec<f32>> {
    let d = model.hidden;
    let heads = model.heads;
    let kv = model.kv_heads;
    let hd = model.head_dim;
    let ffn = model.ffn;
    let p = format!("blk.{layer}");
    let attn_norm = model.norm_weight(&format!("{p}.attn_norm.weight"))?;
    let q_norm = model.norm_weight(&format!("{p}.attn_q_norm.weight"))?;
    let k_norm = model.norm_weight(&format!("{p}.attn_k_norm.weight"))?;
    let ffn_norm = model.norm_weight(&format!("{p}.ffn_norm.weight"))?;

    let mut q = vec![0.0f32; seq * heads * hd];
    let mut k = vec![0.0f32; seq * kv * hd];
    let mut v = vec![0.0f32; seq * kv * hd];
    let mut xn = vec![0.0f32; d];
    for t in 0..seq {
        xn.copy_from_slice(&h[t * d..(t + 1) * d]);
        rmsnorm(&mut xn, &attn_norm, model.eps);
        model.matvec(&format!("{p}.attn_q.weight"), &xn, &mut q[t * heads * hd..(t + 1) * heads * hd])?;
        model.matvec(&format!("{p}.attn_k.weight"), &xn, &mut k[t * kv * hd..(t + 1) * kv * hd])?;
        model.matvec(&format!("{p}.attn_v.weight"), &xn, &mut v[t * kv * hd..(t + 1) * kv * hd])?;
        for head in 0..heads {
            let sl = &mut q[t * heads * hd + head * hd..t * heads * hd + (head + 1) * hd];
            rmsnorm(sl, &q_norm, model.eps);
            rope(sl, t, model.rope_base);
        }
        for head in 0..kv {
            let sl = &mut k[t * kv * hd + head * hd..t * kv * hd + (head + 1) * hd];
            rmsnorm(sl, &k_norm, model.eps);
            rope(sl, t, model.rope_base);
        }
    }

    let group = heads / kv.max(1);
    let mut attn = vec![0.0f32; seq * heads * hd];
    let scale = 1.0 / (hd as f32).sqrt();
    for head in 0..heads {
        let kv_head = head / group.max(1);
        for i in 0..seq {
            let mut scores = vec![0.0f32; i + 1];
            for j in 0..=i {
                let mut s = 0.0f32;
                for x in 0..hd {
                    s += q[i * heads * hd + head * hd + x] * k[j * kv * hd + kv_head * hd + x];
                }
                scores[j] = s * scale;
            }
            softmax(&mut scores);
            for x in 0..hd {
                let mut s = 0.0f32;
                for j in 0..=i {
                    s += scores[j] * v[j * kv * hd + kv_head * hd + x];
                }
                attn[i * heads * hd + head * hd + x] = s;
            }
        }
    }

    let mut y = h.to_vec();
    let mut proj = vec![0.0f32; d];
    for t in 0..seq {
        model.matvec(
            &format!("{p}.attn_output.weight"),
            &attn[t * heads * hd..(t + 1) * heads * hd],
            &mut proj,
        )?;
        for i in 0..d {
            y[t * d + i] += proj[i];
        }
    }

    let mut ff = vec![0.0f32; ffn];
    let mut up = vec![0.0f32; ffn];
    let mut down = vec![0.0f32; d];
    for t in 0..seq {
        xn.copy_from_slice(&y[t * d..(t + 1) * d]);
        rmsnorm(&mut xn, &ffn_norm, model.eps);
        model.matvec(&format!("{p}.ffn_gate.weight"), &xn, &mut ff)?;
        model.matvec(&format!("{p}.ffn_up.weight"), &xn, &mut up)?;
        for i in 0..ffn {
            ff[i] = silu(ff[i]) * up[i];
        }
        model.matvec(&format!("{p}.ffn_down.weight"), &ff, &mut down)?;
        for i in 0..d {
            y[t * d + i] += down[i];
        }
    }
    Ok(y)
}

fn rmsnorm(x: &mut [f32], w: &[f32], eps: f32) {
    let mut ss = 0.0f32;
    for v in x.iter() {
        ss += v * v;
    }
    let inv = 1.0 / (ss / x.len() as f32 + eps).sqrt();
    for i in 0..x.len() {
        let wi = if i < w.len() { w[i] } else { 1.0 };
        x[i] = x[i] * inv * wi;
    }
}

/// Qwen3 uses NeoX-style RoPE: the two halves of the head rotate together.
fn rope(x: &mut [f32], pos: usize, base: f32) {
    let hd = x.len();
    let half = hd / 2;
    for i in 0..half {
        let freq = 1.0 / base.powf((2 * i) as f32 / hd as f32);
        let theta = pos as f32 * freq;
        let (s, c) = theta.sin_cos();
        let x0 = x[i];
        let x1 = x[i + half];
        x[i] = x0 * c - x1 * s;
        x[i + half] = x0 * s + x1 * c;
    }
}

fn softmax(x: &mut [f32]) {
    let m = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut s = 0.0f32;
    for v in x.iter_mut() {
        *v = (*v - m).exp();
        s += *v;
    }
    if s > 0.0 {
        for v in x.iter_mut() {
            *v /= s;
        }
    }
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::write_tiny_qwen3;

    #[test]
    fn tiny_qwen3_embed_is_deterministic_and_finite() {
        let path = std::env::temp_dir().join(format!("tai-qwen-{}.gguf", std::process::id()));
        write_tiny_qwen3(&path).unwrap();
        let model = QwenModel::load(&path).unwrap();
        let mut input = Vec::new();
        for t in [1u32, 2, 3] {
            input.extend_from_slice(&t.to_le_bytes());
        }
        let manifest = crate::models::manifest_from_gguf(&path, "tiny-qwen3").unwrap();
        let a = execute_qwen(&model, &manifest, OPCODE_EMBED, 0, 2, &[3], &input).unwrap();
        let b = execute_qwen(&model, &manifest, OPCODE_EMBED, 0, 2, &[3], &input).unwrap();
        assert_eq!(a.data, b.data);
        let vals = crate::models::bytes_to_f32(&a.data).unwrap();
        assert_eq!(vals.len(), 8);
        assert!(vals.iter().all(|v| v.is_finite()));
        let _ = std::fs::remove_file(&path);
    }
}
