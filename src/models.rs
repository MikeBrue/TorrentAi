//! Stored open-weight models: manifests, piece hashes, GGUF metadata, download and verify.

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

pub const ARCH_ALLOWLIST: &[&str] = &["torrentai.fixture.v1", "qwen3", "llama"];
pub const DEFAULT_PIECE: u32 = 1_048_576;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModelManifest {
    pub architecture_id: String,
    pub architecture: ArchConfig,
    pub precision: String,
    pub piece_size: u32,
    pub files: Vec<ManifestFile>,
    pub layers: Vec<LayerDesc>,
    /// Tensor names and shapes read from the verified file. Part of the model ID.
    #[serde(default)]
    pub tensors: Vec<TensorDesc>,
    pub content_hash: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TensorDesc {
    pub name: String,
    pub shape: Vec<u64>,
    pub dtype: String,
    pub bytes: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ArchConfig {
    pub hidden_size: u32,
    pub n_layers: u32,
    pub n_heads: u32,
    pub vocab_size: u32,
    pub ffn_size: u32,
    pub attention: String,
    pub rope: bool,
    pub norm: String,
    pub activation: String,
    pub quant_layout: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ManifestFile {
    pub path: String,
    pub bytes: u64,
    pub sha256: String,
    pub piece_hashes: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LayerDesc {
    pub index: u16,
    pub name: String,
    pub kind: String,
    pub bytes: u64,
}

impl ModelManifest {
    pub fn model_id(&self) -> [u8; 32] {
        let canon = serde_json::to_vec(self).unwrap_or_default();
        let mut h = Sha256::new();
        h.update(&canon);
        h.finalize().into()
    }

    pub fn model_id_hex(&self) -> String {
        hex::encode(self.model_id())
    }

    pub fn validate_arch(&self) -> Result<()> {
        if !ARCH_ALLOWLIST.contains(&self.architecture_id.as_str()) {
            bail!(
                "architecture {} is not on the runtime allowlist",
                self.architecture_id
            );
        }
        Ok(())
    }
}

pub fn sha256_file(path: &Path) -> Result<(u64, String)> {
    let mut f = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1024 * 1024];
    let mut total = 0u64;
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        total += n as u64;
    }
    Ok((total, hex::encode(hasher.finalize())))
}

pub fn piece_hashes(path: &Path, piece_size: u32) -> Result<Vec<String>> {
    let mut f = File::open(path)?;
    let mut buf = vec![0u8; piece_size as usize];
    let mut out = Vec::new();
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        let mut h = Sha256::new();
        h.update(&buf[..n]);
        out.push(hex::encode(h.finalize()));
        if n < buf.len() {
            break;
        }
    }
    Ok(out)
}

pub fn verify_piece(data: &[u8], expected_hex: &str) -> bool {
    let mut h = Sha256::new();
    h.update(data);
    hex::encode(h.finalize()) == expected_hex
}

pub fn write_manifest(dir: &Path, manifest: &ModelManifest) -> Result<()> {
    fs::create_dir_all(dir)?;
    fs::write(dir.join("manifest.json"), serde_json::to_vec_pretty(manifest)?)?;
    Ok(())
}

pub fn read_manifest(dir: &Path) -> Result<ModelManifest> {
    let p = dir.join("manifest.json");
    let m: ModelManifest = serde_json::from_slice(&fs::read(&p)?)?;
    m.validate_arch()?;
    Ok(m)
}

pub fn verify_stored_model(dir: &Path, expected_sha256: Option<&str>) -> Result<ModelManifest> {
    let manifest = read_manifest(dir)?;
    for file in &manifest.files {
        let path = dir.join(&file.path);
        let (bytes, hash) = sha256_file(&path)?;
        if bytes != file.bytes {
            bail!("{} size {} != manifest {}", file.path, bytes, file.bytes);
        }
        if hash != file.sha256 {
            bail!("{} hash mismatch", file.path);
        }
        let pieces = piece_hashes(&path, manifest.piece_size)?;
        if pieces != file.piece_hashes {
            bail!("{} piece hashes mismatch", file.path);
        }
        if let Some(exp) = expected_sha256 {
            if hash != exp {
                bail!("{} does not match pinned catalog hash", file.path);
            }
        }
    }
    Ok(manifest)
}

/// Build a tiny deterministic fixture model used by tests and the smoke path.
pub fn write_fixture_model(dir: &Path) -> Result<ModelManifest> {
    fs::create_dir_all(dir)?;
    let arch = ArchConfig {
        hidden_size: 16,
        n_layers: 2,
        n_heads: 2,
        vocab_size: 64,
        ffn_size: 32,
        attention: "mha".into(),
        rope: false,
        norm: "rms".into(),
        activation: "silu".into(),
        quant_layout: "fp32".into(),
    };
    let weights = fixture_weights(&arch);
    let weights_path = dir.join("weights.f32");
    fs::write(&weights_path, f32_slice_to_bytes(&weights))?;
    let (bytes, sha) = sha256_file(&weights_path)?;
    let pieces = piece_hashes(&weights_path, DEFAULT_PIECE)?;
    let mut layers = Vec::new();
    for i in 0..arch.n_layers {
        layers.push(LayerDesc {
            index: i as u16,
            name: format!("block.{i}"),
            kind: "fused".into(),
            bytes: layer_weight_count(&arch) as u64 * 4,
        });
    }
    let mut manifest = ModelManifest {
        architecture_id: "torrentai.fixture.v1".into(),
        architecture: arch,
        precision: "fp32".into(),
        piece_size: DEFAULT_PIECE,
        files: vec![ManifestFile {
            path: "weights.f32".into(),
            bytes,
            sha256: sha.clone(),
            piece_hashes: pieces,
        }],
        layers,
        tensors: vec![TensorDesc {
            name: "weights.f32".into(),
            shape: vec![weights.len() as u64],
            dtype: "F32".into(),
            bytes,
        }],
        content_hash: sha,
    };
    // content hash of the exact files; model id is hash of the manifest including that field.
    write_manifest(dir, &manifest)?;
    // Re-read after write so callers get the stored form.
    manifest = read_manifest(dir)?;
    Ok(manifest)
}

pub fn layer_weight_count(arch: &ArchConfig) -> usize {
    let d = arch.hidden_size as usize;
    let f = arch.ffn_size as usize;
    // rms1, q,k,v,o, rms2, up, gate, down
    d + 4 * d * d + d + 3 * d * f
}

pub fn fixture_weights(arch: &ArchConfig) -> Vec<f32> {
    let embed = arch.vocab_size as usize * arch.hidden_size as usize;
    let per = layer_weight_count(arch);
    let n = embed + per * arch.n_layers as usize + arch.hidden_size as usize;
    let mut w = vec![0.0f32; n];
    let mut state = 0xC0FFEE_u32;
    for x in &mut w {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        let u = (state >> 8) as f32 / (1u32 << 24) as f32;
        *x = (u - 0.5) * 0.2;
    }
    w
}

pub fn f32_slice_to_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

pub fn bytes_to_f32(buf: &[u8]) -> Result<Vec<f32>> {
    if buf.len() % 4 != 0 {
        bail!("f32 buffer length {} is not a multiple of 4", buf.len());
    }
    Ok(buf
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect())
}

pub fn load_fixture_weights(dir: &Path) -> Result<(ModelManifest, Vec<f32>)> {
    let manifest = verify_stored_model(dir, None)?;
    let raw = fs::read(dir.join("weights.f32"))?;
    Ok((manifest, bytes_to_f32(&raw)?))
}

/// GGUF metadata: architecture, layer count, hidden size.
pub fn read_gguf_meta(path: &Path) -> Result<GgufMeta> {
    let g = crate::gguf::GgufFile::open(path)?;
    let arch = g.arch().to_string();
    let n_layers = g
        .meta_u32(&format!("{arch}.block_count"))
        .unwrap_or(0);
    let hidden_size = g
        .meta_u32(&format!("{arch}.embedding_length"))
        .unwrap_or(0);
    let name = g
        .meta
        .get("general.name")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    Ok(GgufMeta {
        version: g.version,
        n_tensors: g.tensors.len() as u64,
        architecture: arch,
        n_layers,
        hidden_size,
        name,
    })
}

/// Build the split description from a verified GGUF. Architecture must be on the allowlist.
pub fn manifest_from_gguf(path: &Path, stored_name: &str) -> Result<ModelManifest> {
    let g = crate::gguf::GgufFile::open(path)?;
    let arch_id = g.arch().to_string();
    if !ARCH_ALLOWLIST.contains(&arch_id.as_str()) {
        bail!("architecture {arch_id} is not on the runtime allowlist");
    }
    let hidden = g.meta_u32(&format!("{arch_id}.embedding_length")).unwrap_or(0);
    let n_layers = g.meta_u32(&format!("{arch_id}.block_count")).unwrap_or(0);
    let n_heads = g
        .meta_u32(&format!("{arch_id}.attention.head_count"))
        .unwrap_or(0);
    let ffn = g
        .meta_u32(&format!("{arch_id}.feed_forward_length"))
        .unwrap_or(0);
    let vocab = g
        .tensor("token_embd.weight")
        .and_then(|t| t.dims.get(1).copied())
        .unwrap_or(0) as u32;
    if hidden == 0 || n_layers == 0 {
        bail!("GGUF {} is missing layer count or hidden size", path.display());
    }
    let (bytes, sha) = sha256_file(path)?;
    let pieces = piece_hashes(path, DEFAULT_PIECE)?;
    let mut layers = Vec::new();
    for i in 0..n_layers {
        let prefix = format!("blk.{i}.");
        let layer_bytes: u64 = g
            .tensors
            .iter()
            .filter(|t| t.name.starts_with(&prefix))
            .map(|t| t.nbytes)
            .sum();
        layers.push(LayerDesc {
            index: i as u16,
            name: format!("blk.{i}"),
            kind: "fused".into(),
            bytes: layer_bytes,
        });
    }
    let tensors = g
        .tensors
        .iter()
        .map(|t| TensorDesc {
            name: t.name.clone(),
            shape: t.dims.clone(),
            dtype: t.dtype().to_string(),
            bytes: t.nbytes,
        })
        .collect();
    let file_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(stored_name)
        .to_string();
    let manifest = ModelManifest {
        architecture_id: arch_id.clone(),
        architecture: ArchConfig {
            hidden_size: hidden,
            n_layers,
            n_heads,
            vocab_size: vocab,
            ffn_size: ffn,
            attention: if arch_id == "qwen3" { "gqa".into() } else { "mha".into() },
            rope: true,
            norm: "rms".into(),
            activation: "silu".into(),
            quant_layout: g.precision(),
        },
        precision: g.precision(),
        piece_size: DEFAULT_PIECE,
        files: vec![ManifestFile {
            path: file_name,
            bytes,
            sha256: sha.clone(),
            piece_hashes: pieces,
        }],
        layers,
        tensors,
        content_hash: sha,
    };
    manifest.validate_arch()?;
    Ok(manifest)
}

#[derive(Clone, Debug)]
pub struct GgufMeta {
    pub version: u32,
    pub n_tensors: u64,
    pub architecture: String,
    pub n_layers: u32,
    pub hidden_size: u32,
    pub name: String,
}

pub async fn download_pinned(
    repo: &str,
    filename: &str,
    dest: &Path,
    expected_bytes: u64,
    expected_sha256: &str,
) -> Result<()> {
    let url = format!("https://huggingface.co/{repo}/resolve/main/{filename}");
    download_url(&url, dest, Some(expected_bytes), expected_sha256).await
}

/// Download a verified web address and accept the file only when the hash matches.
/// `expected_bytes` of 0 means the size is not pinned.
pub async fn download_url(
    url: &str,
    dest: &Path,
    expected_bytes: Option<u64>,
    expected_sha256: &str,
) -> Result<()> {
    if expected_sha256.len() != 64 || !expected_sha256.chars().all(|c| c.is_ascii_hexdigit()) {
        bail!("expected hash must be a SHA-256 hex digest from the public source or a pinned catalog");
    }
    if dest.exists() {
        let (bytes, hash) = sha256_file(dest)?;
        let size_ok = expected_bytes.map(|n| n == 0 || n == bytes).unwrap_or(true);
        if size_ok && hash == expected_sha256 {
            return Ok(());
        }
    }
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)?;
    }
    let client = reqwest::Client::builder()
        .user_agent("torrentai/0.1")
        .connect_timeout(std::time::Duration::from_secs(15))
        .timeout(std::time::Duration::from_secs(60 * 60))
        .build()?;
    let mut resp = client.get(url).send().await?.error_for_status()?;
    let tmp = dest.with_extension("partial");
    {
        use std::io::Write;
        let mut file = File::create(&tmp)?;
        while let Some(chunk) = resp.chunk().await? {
            file.write_all(&chunk)?;
        }
        file.flush()?;
    }
    let (bytes, hash) = sha256_file(&tmp)?;
    let size_ok = expected_bytes.map(|n| n == 0 || n == bytes).unwrap_or(true);
    if !size_ok || hash != expected_sha256 {
        let _ = fs::remove_file(&tmp);
        bail!(
            "download verify failed for {url}: got {bytes} bytes sha {hash}, expected {:?} {expected_sha256}",
            expected_bytes
        );
    }
    fs::rename(&tmp, dest)?;
    Ok(())
}

pub fn model_dir(store: &Path, name: &str) -> PathBuf {
    store.join(name)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::env;

    #[test]
    fn fixture_manifest_verifies() {
        let dir = env::temp_dir().join(format!("tai-fix-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let m = write_fixture_model(&dir).unwrap();
        let v = verify_stored_model(&dir, Some(&m.content_hash)).unwrap();
        assert_eq!(v.architecture.n_layers, 2);
        assert_eq!(v.architecture_id, "torrentai.fixture.v1");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn bad_piece_is_rejected() {
        assert!(!verify_piece(b"abc", "00"));
    }
}
