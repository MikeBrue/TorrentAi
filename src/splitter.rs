//! Deterministic splitter. Same parsed job + same stored model always yields the same chunks.
//! Splits only along independent batch items. Decode stays local. Fused stacks stay intact.

use crate::allowlist::*;
use crate::config::PlaceholderConfig;
use crate::idkey::ChunkId;
use crate::models::ModelManifest;
use crate::parser::{tokenize, ParsedJob};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Chunk {
    pub chunk_id: ChunkId,
    pub opcode: u8,
    pub layer_start: u16,
    pub layer_end: u16,
    pub parents: Vec<u64>,
    pub shape: Vec<u32>,
    pub input: Vec<u8>,
    pub local_only: bool,
    pub slice_idx: u32,
}

pub fn split(job: &ParsedJob, manifest: &ModelManifest, placeholders: &PlaceholderConfig) -> Vec<Chunk> {
    if job.job_type == "decode" {
        return vec![Chunk {
            chunk_id: ChunkId::new(0, 0, 0),
            opcode: OPCODE_PREFILL,
            layer_start: 0,
            layer_end: manifest.architecture.n_layers as u16,
            parents: vec![],
            shape: vec![job.sequence],
            input: tokens_bytes(&job.prompts.first().cloned().unwrap_or_default(), manifest),
            local_only: true,
            slice_idx: 0,
        }];
    }

    let opcode = match job.job_type.as_str() {
        "gemm" => OPCODE_GEMM,
        "embeddings" => OPCODE_EMBED,
        "batch_score" => OPCODE_SCORE,
        _ => OPCODE_PREFILL,
    };

    // Fuse consecutive layers into one piece sized to the placeholder memory tier.
    // The tier does not depend on which seed is chosen.
    let tier_bytes = placeholders.chunk_memory_tier_gib as u64 * 1024 * 1024 * 1024;
    let ranges = fuse_layers(manifest, tier_bytes);

    let prompts = if job.prompts.is_empty() {
        vec![job.raw.clone()]
    } else {
        job.prompts.clone()
    };

    let mut chunks = Vec::new();
    for (slice, prompt) in prompts.iter().enumerate() {
        let mut prev: Option<u64> = None;
        for (stage, (ls, le)) in ranges.iter().enumerate() {
            let dag = (slice as u32) * 16 + stage as u32;
            let id = ChunkId::new(stage as u16, dag, slice as u32);
            let (shape, input) = if opcode == OPCODE_GEMM {
                gemm_input(prompt)
            } else {
                let toks = tokenize(prompt, manifest.architecture.vocab_size);
                (vec![toks.len() as u32], u32s_to_bytes(&toks))
            };
            chunks.push(Chunk {
                chunk_id: id,
                opcode,
                layer_start: *ls,
                layer_end: *le,
                parents: prev.into_iter().collect(),
                shape,
                input,
                local_only: false,
                slice_idx: slice as u32,
            });
            prev = Some(id.pack());
        }
    }
    chunks
}

fn fuse_layers(manifest: &ModelManifest, tier_bytes: u64) -> Vec<(u16, u16)> {
    let n = manifest.architecture.n_layers.max(1) as u16;
    if manifest.layers.is_empty() {
        return vec![(0, n)];
    }
    let mut ranges = Vec::new();
    let mut start = 0u16;
    let mut acc = 0u64;
    for layer in &manifest.layers {
        if acc > 0 && acc + layer.bytes > tier_bytes {
            ranges.push((start, layer.index));
            start = layer.index;
            acc = 0;
        }
        acc += layer.bytes;
    }
    ranges.push((start, n));
    ranges
}

fn tokens_bytes(prompt: &str, manifest: &ModelManifest) -> Vec<u8> {
    u32s_to_bytes(&tokenize(prompt, manifest.architecture.vocab_size))
}

fn u32s_to_bytes(v: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn gemm_input(prompt: &str) -> (Vec<u32>, Vec<u8>) {
    // Deterministic 4x4 FP32 A from the prompt hash.
    let mut a = vec![0.0f32; 16];
    let mut state = 1u32;
    for b in prompt.as_bytes() {
        state = state.wrapping_mul(16777619) ^ (*b as u32);
    }
    for x in &mut a {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        *x = ((state >> 8) as f32 / (1u32 << 24) as f32) - 0.5;
    }
    (vec![4, 4, 4], crate::models::f32_slice_to_bytes(&a))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::write_fixture_model;
    use crate::parser::parse_heuristic;
    use std::env;
    use std::fs;

    #[test]
    fn same_job_same_chunks() {
        let dir = env::temp_dir().join(format!("tai-sp-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let m = write_fixture_model(&dir).unwrap();
        let job = parse_heuristic("Embed: one two | three four", false);
        let p = PlaceholderConfig::default();
        let a = split(&job, &m, &p);
        let b = split(&job, &m, &p);
        assert_eq!(a.len(), b.len());
        assert_eq!(a.len(), 2); // two batch items, fused layers in one piece
        assert_eq!(a[0].chunk_id.pack(), b[0].chunk_id.pack());
        assert_eq!(a[0].input, b[0].input);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn decode_is_local_only() {
        let dir = env::temp_dir().join(format!("tai-sp2-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let m = write_fixture_model(&dir).unwrap();
        let job = parse_heuristic("decode: hello", false);
        let chunks = split(&job, &m, &PlaceholderConfig::default());
        assert!(chunks.iter().all(|c| c.local_only));
        let _ = fs::remove_dir_all(&dir);
    }
}
