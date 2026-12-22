//! GGUF reader and a tiny writer used by tests. Tensor bytes stay in the file mapping.

use crate::quant::{type_bytes, type_name};
use anyhow::{bail, Result};
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

#[derive(Clone, Debug)]
pub enum GgufValue {
    U32(u32),
    I32(i32),
    F32(f32),
    U64(u64),
    Bool(bool),
    Str(String),
    ArrLen(u64),
    Other,
}

impl GgufValue {
    pub fn as_u32(&self) -> Option<u32> {
        match self {
            GgufValue::U32(v) => Some(*v),
            GgufValue::I32(v) if *v >= 0 => Some(*v as u32),
            GgufValue::U64(v) => Some(*v as u32),
            _ => None,
        }
    }
    pub fn as_f32(&self) -> Option<f32> {
        match self {
            GgufValue::F32(v) => Some(*v),
            GgufValue::U32(v) => Some(*v as f32),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            GgufValue::Str(s) => Some(s),
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct GgufTensor {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: u32,
    pub offset: u64,
    pub nbytes: u64,
}

impl GgufTensor {
    pub fn elements(&self) -> u64 {
        self.dims.iter().product::<u64>().max(1)
    }
    pub fn dtype(&self) -> &'static str {
        type_name(self.ggml_type)
    }
}

#[derive(Clone, Debug)]
pub struct GgufFile {
    pub path: PathBuf,
    pub version: u32,
    pub meta: HashMap<String, GgufValue>,
    pub tensors: Vec<GgufTensor>,
    pub data_offset: u64,
    pub alignment: u64,
}

impl GgufFile {
    pub fn open(path: &Path) -> Result<Self> {
        let mut f = File::open(path)?;
        let mut magic = [0u8; 4];
        f.read_exact(&mut magic)?;
        if &magic != b"GGUF" {
            bail!("not a GGUF file");
        }
        let version = read_u32(&mut f)?;
        if version < 2 || version > 3 {
            bail!("unsupported GGUF version {version}");
        }
        let n_tensors = read_u64(&mut f)?;
        let n_kv = read_u64(&mut f)?;
        let mut meta = HashMap::new();
        for _ in 0..n_kv {
            let key = read_string(&mut f)?;
            let ty = read_u32(&mut f)?;
            let value = read_value(&mut f, ty)?;
            meta.insert(key, value);
        }
        let alignment = meta
            .get("general.alignment")
            .and_then(|v| v.as_u32())
            .unwrap_or(32) as u64;
        let mut tensors = Vec::new();
        for _ in 0..n_tensors {
            let name = read_string(&mut f)?;
            let n_dims = read_u32(&mut f)?;
            let mut dims = Vec::new();
            for _ in 0..n_dims {
                dims.push(read_u64(&mut f)?);
            }
            let ggml_type = read_u32(&mut f)?;
            let offset = read_u64(&mut f)?;
            let elements = dims.iter().product::<u64>().max(1);
            let nbytes = type_bytes(ggml_type, elements).unwrap_or(0);
            tensors.push(GgufTensor {
                name,
                dims,
                ggml_type,
                offset,
                nbytes,
            });
        }
        let pos = f.stream_position()?;
        let data_offset = align_up(pos, alignment);
        Ok(Self {
            path: path.to_path_buf(),
            version,
            meta,
            tensors,
            data_offset,
            alignment,
        })
    }

    pub fn arch(&self) -> &str {
        self.meta
            .get("general.architecture")
            .and_then(|v| v.as_str())
            .unwrap_or("")
    }

    pub fn meta_u32(&self, key: &str) -> Option<u32> {
        self.meta.get(key).and_then(|v| v.as_u32())
    }

    pub fn meta_f32(&self, key: &str) -> Option<f32> {
        self.meta.get(key).and_then(|v| v.as_f32())
    }

    pub fn tensor(&self, name: &str) -> Option<&GgufTensor> {
        self.tensors.iter().find(|t| t.name == name)
    }

    pub fn read_tensor_bytes(&self, tensor: &GgufTensor) -> Result<Vec<u8>> {
        if tensor.nbytes == 0 {
            bail!("tensor {} has unsupported type {}", tensor.name, tensor.ggml_type);
        }
        let mut f = File::open(&self.path)?;
        f.seek(SeekFrom::Start(self.data_offset + tensor.offset))?;
        let mut buf = vec![0u8; tensor.nbytes as usize];
        f.read_exact(&mut buf)?;
        Ok(buf)
    }

    pub fn precision(&self) -> String {
        let mut counts: HashMap<&str, u64> = HashMap::new();
        for t in &self.tensors {
            *counts.entry(t.dtype()).or_insert(0) += t.elements();
        }
        counts
            .into_iter()
            .max_by_key(|(_, n)| *n)
            .map(|(k, _)| k.to_string())
            .unwrap_or_else(|| "unknown".into())
    }
}

fn align_up(v: u64, a: u64) -> u64 {
    if a == 0 {
        v
    } else {
        (v + a - 1) / a * a
    }
}

fn read_u32(f: &mut File) -> Result<u32> {
    let mut b = [0u8; 4];
    f.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}
fn read_i32(f: &mut File) -> Result<i32> {
    let mut b = [0u8; 4];
    f.read_exact(&mut b)?;
    Ok(i32::from_le_bytes(b))
}
fn read_u64(f: &mut File) -> Result<u64> {
    let mut b = [0u8; 8];
    f.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}
fn read_f32(f: &mut File) -> Result<f32> {
    let mut b = [0u8; 4];
    f.read_exact(&mut b)?;
    Ok(f32::from_le_bytes(b))
}
fn read_string(f: &mut File) -> Result<String> {
    let n = read_u64(f)? as usize;
    if n > 16 * 1024 * 1024 {
        bail!("gguf string too long");
    }
    let mut b = vec![0u8; n];
    f.read_exact(&mut b)?;
    Ok(String::from_utf8_lossy(&b).into_owned())
}

fn read_value(f: &mut File, ty: u32) -> Result<GgufValue> {
    Ok(match ty {
        0 => {
            let mut b = [0u8; 1];
            f.read_exact(&mut b)?;
            GgufValue::U32(b[0] as u32)
        }
        1 => {
            let mut b = [0u8; 1];
            f.read_exact(&mut b)?;
            GgufValue::I32(b[0] as i8 as i32)
        }
        2 => {
            let mut b = [0u8; 2];
            f.read_exact(&mut b)?;
            GgufValue::U32(u16::from_le_bytes(b) as u32)
        }
        3 => {
            let mut b = [0u8; 2];
            f.read_exact(&mut b)?;
            GgufValue::I32(i16::from_le_bytes(b) as i32)
        }
        4 => GgufValue::U32(read_u32(f)?),
        5 => GgufValue::I32(read_i32(f)?),
        6 => GgufValue::F32(read_f32(f)?),
        7 => {
            let mut b = [0u8; 1];
            f.read_exact(&mut b)?;
            GgufValue::Bool(b[0] != 0)
        }
        8 => GgufValue::Str(read_string(f)?),
        9 => {
            let inner = read_u32(f)?;
            let n = read_u64(f)?;
            for _ in 0..n {
                let _ = read_value(f, inner)?;
            }
            GgufValue::ArrLen(n)
        }
        10 => GgufValue::U64(read_u64(f)?),
        11 => {
            let mut b = [0u8; 8];
            f.read_exact(&mut b)?;
            GgufValue::Other
        }
        12 => {
            let mut b = [0u8; 8];
            f.read_exact(&mut b)?;
            GgufValue::F32(f64::from_le_bytes(b) as f32)
        }
        _ => bail!("unknown gguf value type {ty}"),
    })
}

/// Write a tiny F32 Qwen3-shaped GGUF for tests. Not a trained model.
pub fn write_tiny_qwen3(path: &Path) -> Result<()> {
    let hidden = 8u32;
    let layers = 2u32;
    let heads = 2u32;
    let kv_heads = 1u32;
    let head_dim = 4u32;
    let ffn = 16u32;
    let vocab = 32u32;

    let mut kvs: Vec<(String, u32, Vec<u8>)> = Vec::new();
    push_str(&mut kvs, "general.architecture", "qwen3");
    push_str(&mut kvs, "general.name", "tiny-qwen3");
    push_u32(&mut kvs, "qwen3.embedding_length", hidden);
    push_u32(&mut kvs, "qwen3.block_count", layers);
    push_u32(&mut kvs, "qwen3.attention.head_count", heads);
    push_u32(&mut kvs, "qwen3.attention.head_count_kv", kv_heads);
    push_u32(&mut kvs, "qwen3.attention.key_length", head_dim);
    push_u32(&mut kvs, "qwen3.attention.value_length", head_dim);
    push_u32(&mut kvs, "qwen3.feed_forward_length", ffn);
    push_u32(&mut kvs, "qwen3.context_length", 128);
    push_f32(&mut kvs, "qwen3.rope.freq_base", 10000.0);
    push_f32(&mut kvs, "qwen3.attention.layer_norm_rms_epsilon", 1e-6);
    push_u32(&mut kvs, "qwen3.vocab_size", vocab);

    let mut tensors: Vec<(String, Vec<u64>, Vec<f32>)> = Vec::new();
    tensors.push(("token_embd.weight".into(), vec![hidden as u64, vocab as u64], patterned(hidden * vocab, 1)));
    tensors.push(("output_norm.weight".into(), vec![hidden as u64], vec![1.0; hidden as usize]));
    for i in 0..layers {
        let p = format!("blk.{i}");
        tensors.push((format!("{p}.attn_norm.weight"), vec![hidden as u64], vec![1.0; hidden as usize]));
        tensors.push((
            format!("{p}.attn_q.weight"),
            vec![hidden as u64, (heads * head_dim) as u64],
            patterned(hidden * heads * head_dim, 2 + i),
        ));
        tensors.push((
            format!("{p}.attn_k.weight"),
            vec![hidden as u64, (kv_heads * head_dim) as u64],
            patterned(hidden * kv_heads * head_dim, 3 + i),
        ));
        tensors.push((
            format!("{p}.attn_v.weight"),
            vec![hidden as u64, (kv_heads * head_dim) as u64],
            patterned(hidden * kv_heads * head_dim, 4 + i),
        ));
        tensors.push((
            format!("{p}.attn_output.weight"),
            vec![(heads * head_dim) as u64, hidden as u64],
            patterned(heads * head_dim * hidden, 5 + i),
        ));
        tensors.push((format!("{p}.attn_q_norm.weight"), vec![head_dim as u64], vec![1.0; head_dim as usize]));
        tensors.push((format!("{p}.attn_k_norm.weight"), vec![head_dim as u64], vec![1.0; head_dim as usize]));
        tensors.push((format!("{p}.ffn_norm.weight"), vec![hidden as u64], vec![1.0; hidden as usize]));
        tensors.push((
            format!("{p}.ffn_gate.weight"),
            vec![hidden as u64, ffn as u64],
            patterned(hidden * ffn, 6 + i),
        ));
        tensors.push((
            format!("{p}.ffn_up.weight"),
            vec![hidden as u64, ffn as u64],
            patterned(hidden * ffn, 7 + i),
        ));
        tensors.push((
            format!("{p}.ffn_down.weight"),
            vec![ffn as u64, hidden as u64],
            patterned(ffn * hidden, 8 + i),
        ));
    }

    let mut body = Vec::new();
    body.extend_from_slice(b"GGUF");
    body.extend_from_slice(&3u32.to_le_bytes());
    body.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    body.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
    for (k, ty, val) in &kvs {
        write_string(&mut body, k);
        body.extend_from_slice(&ty.to_le_bytes());
        body.extend_from_slice(val);
    }
    let mut offset = 0u64;
    let mut blobs = Vec::new();
    for (name, dims, data) in &tensors {
        write_string(&mut body, name);
        body.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for d in dims {
            body.extend_from_slice(&d.to_le_bytes());
        }
        body.extend_from_slice(&0u32.to_le_bytes()); // F32
        body.extend_from_slice(&offset.to_le_bytes());
        let mut raw = Vec::new();
        for x in data {
            raw.extend_from_slice(&x.to_le_bytes());
        }
        offset += raw.len() as u64;
        // keep tensor data 32-byte aligned like the reader expects between tensors? GGUF aligns the data section, tensor offsets are relative and packed.
        blobs.push(raw);
    }
    let aligned = align_up(body.len() as u64, 32) as usize;
    body.resize(aligned, 0);
    for raw in blobs {
        body.extend_from_slice(&raw);
    }
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(path, body)?;
    Ok(())
}

fn patterned(n: u32, salt: u32) -> Vec<f32> {
    let mut state = 0xA5A5_0000u32 ^ salt.wrapping_mul(2654435761);
    (0..n)
        .map(|_| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            let u = (state >> 8) as f32 / (1u32 << 24) as f32;
            (u - 0.5) * 0.2
        })
        .collect()
}

fn push_str(kvs: &mut Vec<(String, u32, Vec<u8>)>, key: &str, val: &str) {
    let mut b = Vec::new();
    write_string(&mut b, val);
    kvs.push((key.into(), 8, b));
}
fn push_u32(kvs: &mut Vec<(String, u32, Vec<u8>)>, key: &str, val: u32) {
    kvs.push((key.into(), 4, val.to_le_bytes().to_vec()));
}
fn push_f32(kvs: &mut Vec<(String, u32, Vec<u8>)>, key: &str, val: f32) {
    kvs.push((key.into(), 6, val.to_le_bytes().to_vec()));
}
fn write_string(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiny_qwen3_roundtrip() {
        let path = std::env::temp_dir().join(format!("tai-gguf-{}.gguf", std::process::id()));
        write_tiny_qwen3(&path).unwrap();
        let g = GgufFile::open(&path).unwrap();
        assert_eq!(g.arch(), "qwen3");
        assert_eq!(g.meta_u32("qwen3.block_count"), Some(2));
        assert!(g.tensor("blk.0.attn_q.weight").is_some());
        let t = g.tensor("token_embd.weight").unwrap();
        let bytes = g.read_tensor_bytes(t).unwrap();
        assert_eq!(bytes.len() as u64, t.nbytes);
        let _ = std::fs::remove_file(&path);
    }
}
