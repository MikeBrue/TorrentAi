//! Stored-model catalog: add from a verified source, seed a new open model,
//! fetch pieces from seeds that already hold a verified copy, and advertise only after the check.

use crate::config::Config;
use crate::frame::{Frame, FrameType};
use crate::identity::Identity;
use crate::messages::{ModelPiece, ModelPieceRequest};
use crate::models::{
    download_url, manifest_from_gguf, piece_hashes, read_manifest, sha256_file, verify_piece,
    verify_stored_model, write_manifest, ModelManifest, DEFAULT_PIECE,
};
use crate::link::PeerLink;
use crate::relay::RelayClient;
use std::sync::Arc;
use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

/// Reserved piece index. The payload is the manifest JSON, the split description.
pub const MANIFEST_PIECE: u32 = u32::MAX;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CatalogEntry {
    pub name: String,
    pub model_id: String,
    pub content_hash: String,
    pub precision: String,
    pub bytes: u64,
    pub source: String,
    pub verified: bool,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Catalog {
    pub models: Vec<CatalogEntry>,
}

pub fn catalog_path(store: &Path) -> PathBuf {
    store.join("catalog.json")
}

pub fn load_catalog(store: &Path) -> Catalog {
    let path = catalog_path(store);
    fs::read(&path)
        .ok()
        .and_then(|b| serde_json::from_slice(&b).ok())
        .unwrap_or_default()
}

pub fn save_catalog(store: &Path, catalog: &Catalog) -> Result<()> {
    fs::create_dir_all(store)?;
    fs::write(catalog_path(store), serde_json::to_vec_pretty(catalog)?)?;
    Ok(())
}

/// Models whose files and piece hashes still match the stored manifest.
/// A model is fully hashed once. Later checks reuse that result while the file size and mtime stay the same.
pub fn verified_models(store: &Path) -> Result<Vec<(String, ModelManifest, PathBuf)>> {
    let mut out = Vec::new();
    if !store.exists() {
        return Ok(out);
    }
    for entry in fs::read_dir(store)? {
        let entry = entry?;
        let dir = entry.path();
        if !dir.is_dir() || !dir.join("manifest.json").exists() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().into_owned();
        match verified_manifest(&dir) {
            Ok(m) => out.push((name, m, dir)),
            Err(_) => continue,
        }
    }
    Ok(out)
}

#[derive(Serialize, Deserialize)]
struct VerifyStamp {
    content_hash: String,
    bytes: u64,
    mtime_secs: u64,
}

fn stamp_path(dir: &Path) -> PathBuf {
    dir.join(".verified")
}

fn file_stamp(path: &Path) -> Option<(u64, u64)> {
    let meta = fs::metadata(path).ok()?;
    let mtime = meta
        .modified()
        .ok()?
        .duration_since(std::time::UNIX_EPOCH)
        .ok()?
        .as_secs();
    Some((meta.len(), mtime))
}

fn stamp_matches(dir: &Path, manifest: &ModelManifest) -> bool {
    let Ok(raw) = fs::read(stamp_path(dir)) else {
        return false;
    };
    let Ok(stamp) = serde_json::from_slice::<VerifyStamp>(&raw) else {
        return false;
    };
    if stamp.content_hash != manifest.content_hash {
        return false;
    }
    let Some(file) = manifest.files.first() else {
        return false;
    };
    let Some((len, mtime)) = file_stamp(&dir.join(&file.path)) else {
        return false;
    };
    len == stamp.bytes && mtime == stamp.mtime_secs && len == file.bytes
}

fn write_stamp(dir: &Path, manifest: &ModelManifest) {
    let Some(file) = manifest.files.first() else {
        return;
    };
    let Some((bytes, mtime_secs)) = file_stamp(&dir.join(&file.path)) else {
        return;
    };
    let stamp = VerifyStamp {
        content_hash: manifest.content_hash.clone(),
        bytes,
        mtime_secs,
    };
    if let Ok(raw) = serde_json::to_vec(&stamp) {
        let _ = fs::write(stamp_path(dir), raw);
    }
}

fn verified_manifest(dir: &Path) -> Result<ModelManifest> {
    let manifest = read_manifest(dir)?;
    if stamp_matches(dir, &manifest) {
        return Ok(manifest);
    }
    match verify_stored_model(dir, None) {
        Ok(m) => {
            write_stamp(dir, &m);
            Ok(m)
        }
        Err(e) => {
            let _ = fs::remove_file(stamp_path(dir));
            Err(e)
        }
    }
}

pub fn find_verified(store: &Path, model_hash: &[u8; 32]) -> Option<(ModelManifest, PathBuf)> {
    let models = verified_models(store).ok()?;
    for (_, m, dir) in models {
        if m.model_id() == *model_hash || content_hash_bytes(&m) == *model_hash {
            return Some((m, dir));
        }
    }
    None
}

pub fn content_hash_bytes(m: &ModelManifest) -> [u8; 32] {
    let mut h = [0u8; 32];
    if let Ok(raw) = hex::decode(&m.content_hash) {
        if raw.len() == 32 {
            h.copy_from_slice(&raw);
        }
    }
    h
}

fn record(store: &Path, name: &str, manifest: &ModelManifest, source: &str) -> Result<()> {
    let mut cat = load_catalog(store);
    cat.models.retain(|e| e.name != name);
    cat.models.push(CatalogEntry {
        name: name.to_string(),
        model_id: manifest.model_id_hex(),
        content_hash: manifest.content_hash.clone(),
        precision: manifest.precision.clone(),
        bytes: manifest.files.iter().map(|f| f.bytes).sum(),
        source: source.to_string(),
        verified: true,
    });
    save_catalog(store, &cat)
}

/// Install a file that already matched `expected_sha256`. Builds and stores the manifest.
pub fn install_verified(
    store: &Path,
    name: &str,
    file: &Path,
    expected_sha256: &str,
    source: &str,
) -> Result<ModelManifest> {
    let (bytes, hash) = sha256_file(file)?;
    if hash != expected_sha256 {
        bail!(
            "{name} hash {hash} does not match the expected content hash {expected_sha256}; not advertised"
        );
    }
    let dir = store.join(name);
    fs::create_dir_all(&dir)?;
    let filename = file
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("model.gguf");
    let dest = dir.join(filename);
    if file != dest {
        fs::copy(file, &dest)?;
    }
    let mut manifest = manifest_from_gguf(&dest, name)?;
    if manifest.content_hash != expected_sha256 {
        let _ = fs::remove_dir_all(&dir);
        bail!("manifest content hash does not match the expected hash");
    }
    // Keep the stored filename in the manifest.
    if let Some(f) = manifest.files.first_mut() {
        f.path = filename.to_string();
        f.bytes = bytes;
    }
    write_manifest(&dir, &manifest)?;
    let manifest = verify_stored_model(&dir, Some(expected_sha256))?;
    write_stamp(&dir, &manifest);
    record(store, name, &manifest, source)?;
    Ok(manifest)
}

pub async fn huggingface_sha256(repo: &str, filename: &str) -> Result<String> {
    let url = format!("https://huggingface.co/api/models/{repo}/tree/main");
    let client = reqwest::Client::builder()
        .user_agent("torrentai/0.1")
        .build()?;
    let body = client.get(&url).send().await?.error_for_status()?.bytes().await?;
    let rows: Vec<serde_json::Value> = serde_json::from_slice(&body)?;
    for row in rows {
        if row.get("path").and_then(|p| p.as_str()) == Some(filename) {
            if let Some(oid) = row.pointer("/lfs/oid").and_then(|v| v.as_str()) {
                return Ok(oid.to_string());
            }
        }
    }
    bail!("Hugging Face did not publish a checksum for {repo}/{filename}")
}

pub struct AddRequest {
    pub name: String,
    pub hf_repo: Option<String>,
    pub filename: Option<String>,
    pub url: Option<String>,
    pub sha256: Option<String>,
    pub bytes: Option<u64>,
}

/// Add from Hugging Face or another web address. Falls back to seeds when the web source fails.
pub async fn add_external(cfg: &Config, identity: &Identity, req: AddRequest) -> Result<ModelManifest> {
    let expected = match (&req.sha256, &req.hf_repo, &req.filename) {
        (Some(h), _, _) => h.clone(),
        (None, Some(repo), Some(file)) => huggingface_sha256(repo, file).await?,
        _ => bail!("an expected SHA-256 is required: pass --sha256 or use a Hugging Face file that publishes one"),
    };
    let filename = req
        .filename
        .clone()
        .or_else(|| {
            req.url
                .as_ref()
                .and_then(|u| u.rsplit('/').next().map(|s| s.to_string()))
        })
        .unwrap_or_else(|| format!("{}.gguf", req.name));
    let staging = cfg
        .models
        .store_dir
        .join(".downloads")
        .join(&filename);
    let url = if let Some(repo) = &req.hf_repo {
        format!("https://huggingface.co/{repo}/resolve/main/{filename}")
    } else if let Some(url) = &req.url {
        url.clone()
    } else {
        bail!("add needs --hf or --url");
    };
    let source = if req.hf_repo.is_some() {
        format!("hf:{}", req.hf_repo.clone().unwrap_or_default())
    } else {
        format!("url:{url}")
    };
    match download_url(&url, &staging, req.bytes, &expected).await {
        Ok(()) => {
            let manifest = install_verified(&cfg.models.store_dir, &req.name, &staging, &expected, &source)?;
            let _ = fs::remove_file(&staging);
            Ok(manifest)
        }
        Err(web_err) => {
            let _ = fs::remove_file(&staging);
            match fetch_from_seeds(cfg, identity, &req.name, &expected, None).await {
                Ok(m) => Ok(m),
                Err(seed_err) => bail!(
                    "web source failed ({web_err:#}); seed fetch failed ({seed_err:#})"
                ),
            }
        }
    }
}

/// Add a local GGUF. Rejected unless a trusted expected hash is supplied.
pub fn add_local(cfg: &Config, name: &str, path: &Path, sha256: Option<&str>) -> Result<ModelManifest> {
    let Some(expected) = sha256 else {
        bail!(
            "local file rejected: no trusted expected hash. Pass --sha256 from the public source or pinned catalog, or use `models seed` to record a new open model"
        );
    };
    install_verified(&cfg.models.store_dir, name, path, expected, "local")
}

/// Seed a new open-weight model. Records the computed manifest. There are no private models.
pub fn seed_new(cfg: &Config, name: &str, path: &Path) -> Result<ModelManifest> {
    let (_, hash) = sha256_file(path)?;
    // The computed content hash becomes this node's catalog entry for the new model.
    install_verified(
        &cfg.models.store_dir,
        name,
        path,
        &hash,
        "seeded-open-model",
    )
}

/// If a pinned GGUF is already on disk and matches its hash, store its manifest so it can be advertised.
pub fn ensure_pinned_manifests(cfg: &Config) -> Result<()> {
    for pin in &cfg.models.seed_models {
        let dir = cfg.models.store_dir.join(&pin.name);
        if dir.join("manifest.json").exists() {
            continue;
        }
        let candidates = [
            cfg.models.store_dir.join(&pin.filename),
            cfg.models.store_dir.join(&pin.name).join(&pin.filename),
        ];
        for path in candidates {
            if !path.exists() {
                continue;
            }
            let (bytes, hash) = sha256_file(&path)?;
            if bytes == pin.bytes && hash == pin.sha256 {
                let _ = install_verified(
                    &cfg.models.store_dir,
                    &pin.name,
                    &path,
                    &pin.sha256,
                    &format!("pinned:{}", pin.repo),
                );
            }
        }
    }
    Ok(())
}

pub fn split_description(store: &Path, name: &str) -> Result<ModelManifest> {
    let dir = store.join(name);
    let manifest = read_manifest(&dir)?;
    verify_stored_model(&dir, Some(&manifest.content_hash))?;
    Ok(manifest)
}

/// Fetch a named model before a job splits. Uses the pinned hash or the supplied content hash.
pub async fn ensure_named_model(
    cfg: &Config,
    identity: &Identity,
    name: &str,
    expected_sha256: Option<&str>,
) -> Result<ModelManifest> {
    let dir = cfg.models.store_dir.join(name);
    if dir.join("manifest.json").exists() {
        if let Ok(m) = verify_stored_model(&dir, expected_sha256) {
            return Ok(m);
        }
    }
    if let Some(pin) = cfg.models.seed_models.iter().find(|p| p.name == name) {
        return add_external(
            cfg,
            identity,
            AddRequest {
                name: name.to_string(),
                hf_repo: Some(pin.repo.clone()),
                filename: Some(pin.filename.clone()),
                url: None,
                sha256: Some(pin.sha256.clone()),
                bytes: Some(pin.bytes),
            },
        )
        .await;
    }
    let Some(hash) = expected_sha256 else {
        bail!("model {name} is not stored and no expected content hash is available to fetch it");
    };
    fetch_from_seeds(cfg, identity, name, hash, None).await
}

/// Ask configured seeds for a manifest whose model ID matches. The model ID is the manifest hash.
pub async fn fetch_manifest_for_id(
    cfg: &Config,
    identity: &Identity,
    model_id_hex: &str,
) -> Result<ModelManifest> {
    let peers = seed_endpoints(cfg);
    let mut relay = None;
    for (host, port, _, key) in &peers {
        if let Ok(m) = request_manifest(
            cfg,
            identity,
            host,
            *port,
            key.as_deref(),
            model_id_hex,
            Some(model_id_hex),
            &mut relay,
        )
        .await
        {
            if m.model_id_hex() == model_id_hex {
                m.validate_arch()?;
                return Ok(m);
            }
        }
    }
    bail!("no seed returned a manifest for model {model_id_hex}")
}

/// Fetch a verified copy from seeds. Each piece is checked against the manifest, not the seed's hash.
pub async fn fetch_from_seeds(
    cfg: &Config,
    identity: &Identity,
    name: &str,
    expected_sha256: &str,
    model_id_hex: Option<&str>,
) -> Result<ModelManifest> {
    let peers = seed_endpoints(cfg);
    if peers.is_empty() {
        bail!("no seed endpoints configured to fetch model pieces");
    }
    let mut relay = None;
    let mut manifest: Option<ModelManifest> = None;
    // Prefer a manifest already in the local catalog, keyed by the expected content hash.
    if let Ok(models) = verified_models(&cfg.models.store_dir) {
        for (_, m, _) in models {
            if m.content_hash == expected_sha256 {
                manifest = Some(m);
                break;
            }
        }
    }
    if manifest.is_none() {
        for (host, port, _, key) in &peers {
            if let Ok(m) = request_manifest(cfg, identity, host, *port, key.as_deref(), expected_sha256, model_id_hex, &mut relay).await {
                if m.content_hash != expected_sha256 {
                    continue;
                }
                if let Some(id) = model_id_hex {
                    if m.model_id_hex() != id {
                        continue;
                    }
                }
                m.validate_arch()?;
                manifest = Some(m);
                break;
            }
        }
    }
    let manifest = manifest.context("could not obtain a manifest whose content hash matches the expected hash")?;
    let file = manifest
        .files
        .first()
        .context("manifest has no files")?;
    let dir = cfg.models.store_dir.join(name);
    fs::create_dir_all(&dir)?;
    let dest = dir.join(&file.path);
    let mut out = fs::File::create(&dest)?;
    let piece_size = manifest.piece_size as usize;
    let mut sessions: Vec<Option<PeerLink>> = Vec::new();
    for _ in &peers {
        sessions.push(None);
    }
    for (idx, expected_piece) in file.piece_hashes.iter().enumerate() {
        let mut got = None;
        for (peer_idx, (host, port, _, key)) in peers.iter().enumerate() {
            if sessions[peer_idx].is_none() {
                if let Ok(session) = open_peer(cfg, identity, host, *port, key.as_deref(), &mut relay).await {
                    sessions[peer_idx] = Some(session);
                }
            }
            let Some(session) = sessions[peer_idx].as_mut() else {
                continue;
            };
            match request_piece_on(session, &manifest, idx as u32).await {
                Ok(data) if verify_piece(&data, expected_piece) => {
                    got = Some(data);
                    break;
                }
                _ => {
                    sessions[peer_idx] = None;
                }
            }
        }
        let data = got.with_context(|| format!("piece {idx} failed verification on every seed"))?;
        let expect_len = if idx + 1 == file.piece_hashes.len() {
            (file.bytes as usize).saturating_sub(idx * piece_size)
        } else {
            piece_size
        };
        if data.len() != expect_len {
            bail!("piece {idx} length {} does not match the manifest", data.len());
        }
        use std::io::Write;
        out.write_all(&data)?;
    }
    out.sync_all()?;
    let (bytes, hash) = sha256_file(&dest)?;
    if bytes != file.bytes || hash != expected_sha256 {
        let _ = fs::remove_file(&dest);
        bail!("assembled model failed the whole-file content hash check");
    }
    let pieces = piece_hashes(&dest, manifest.piece_size.max(DEFAULT_PIECE))?;
    if pieces != file.piece_hashes {
        let _ = fs::remove_file(&dest);
        bail!("assembled piece hashes do not match the manifest");
    }
    write_manifest(&dir, &manifest)?;
    let stored = verify_stored_model(&dir, Some(expected_sha256))?;
    record(&cfg.models.store_dir, name, &stored, "seeds")?;
    Ok(stored)
}

fn seed_endpoints(cfg: &Config) -> Vec<(String, u16, String, Option<String>)> {
    let mut out = Vec::new();
    for p in &cfg.network.peers {
        let key = if p.ed25519.is_empty() {
            None
        } else {
            Some(p.ed25519.clone())
        };
        out.push((p.host.clone(), p.data_port, p.name.clone(), key));
    }
    out
}

async fn open_peer(
    cfg: &Config,
    identity: &Identity,
    host: &str,
    port: u16,
    key_hex: Option<&str>,
    relay: &mut Option<Arc<RelayClient>>,
) -> Result<PeerLink> {
    let key = match key_hex {
        Some(h) => {
            let raw = hex::decode(h)?;
            if raw.len() != 32 {
                bail!("peer ed25519 key must be 32 bytes");
            }
            let mut out = [0u8; 32];
            out.copy_from_slice(&raw);
            Some(out)
        }
        None => None,
    };
    crate::link::connect_peer(cfg, identity, host, port, key, relay).await
}

async fn request_manifest(
    cfg: &Config,
    identity: &Identity,
    host: &str,
    port: u16,
    key_hex: Option<&str>,
    expected_sha256: &str,
    model_id_hex: Option<&str>,
    relay: &mut Option<Arc<RelayClient>>,
) -> Result<ModelManifest> {
    let mut hash = [0u8; 32];
    let hex_src = model_id_hex.unwrap_or(expected_sha256);
    let raw = hex::decode(hex_src)?;
    if raw.len() != 32 {
        bail!("model hash must be 32 bytes");
    }
    hash.copy_from_slice(&raw);
    let piece = request_raw(cfg, identity, host, port, key_hex, hash, MANIFEST_PIECE, relay).await?;
    if piece.refused {
        bail!("seed refused the manifest");
    }
    let manifest: ModelManifest = serde_json::from_slice(&piece.data)?;
    Ok(manifest)
}

async fn request_piece_on(
    session: &mut PeerLink,
    manifest: &ModelManifest,
    index: u32,
) -> Result<Vec<u8>> {
    let req = ModelPieceRequest {
        model_hash: content_hash_bytes(manifest),
        piece_index: index,
    };
    session
        .send_frame(&Frame::new(FrameType::ModelPieceRequest, req.encode()))
        .await?;
    let reply = session.recv_frame().await?;
    if reply.frame_type != FrameType::ModelPiece {
        bail!("expected MODEL_PIECE");
    }
    let piece = ModelPiece::decode(&reply.payload)?;
    if piece.refused {
        bail!("seed refused piece {index}");
    }
    // The hash sent by the seed is not the check. The caller verifies against the manifest.
    Ok(piece.data)
}

async fn request_raw(
    cfg: &Config,
    identity: &Identity,
    host: &str,
    port: u16,
    key_hex: Option<&str>,
    model_hash: [u8; 32],
    index: u32,
    relay: &mut Option<Arc<RelayClient>>,
) -> Result<ModelPiece> {
    let mut session = open_peer(cfg, identity, host, port, key_hex, relay).await?;
    let req = ModelPieceRequest {
        model_hash,
        piece_index: index,
    };
    session
        .send_frame(&Frame::new(FrameType::ModelPieceRequest, req.encode()))
        .await?;
    let reply = session.recv_frame().await?;
    if reply.frame_type != FrameType::ModelPiece {
        bail!("expected MODEL_PIECE");
    }
    Ok(ModelPiece::decode(&reply.payload)?)
}

pub fn serve_manifest_bytes(manifest: &ModelManifest) -> Result<Vec<u8>> {
    Ok(serde_json::to_vec(manifest)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;
    use crate::gguf::write_tiny_qwen3;

    #[test]
    fn local_add_without_hash_is_rejected() {
        let dir = std::env::temp_dir().join(format!("tai-cat-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let cfg = Config::loopback(dir.clone());
        let gguf = dir.join("tiny.gguf");
        write_tiny_qwen3(&gguf).unwrap();
        let err = add_local(&cfg, "tiny", &gguf, None).unwrap_err().to_string();
        assert!(err.contains("no trusted expected hash"), "{err}");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn seed_new_model_builds_manifest_and_split_description() {
        let dir = std::env::temp_dir().join(format!("tai-seed-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let cfg = Config::loopback(dir.clone());
        fs::create_dir_all(&cfg.models.store_dir).unwrap();
        let gguf = dir.join("tiny.gguf");
        write_tiny_qwen3(&gguf).unwrap();
        let m = seed_new(&cfg, "tiny-qwen3", &gguf).unwrap();
        assert_eq!(m.architecture_id, "qwen3");
        assert_eq!(m.architecture.n_layers, 2);
        assert!(!m.layers.is_empty());
        assert!(!m.tensors.is_empty());
        assert!(!m.files[0].piece_hashes.is_empty());
        let split = split_description(&cfg.models.store_dir, "tiny-qwen3").unwrap();
        assert_eq!(split.model_id_hex(), m.model_id_hex());
        let cat = load_catalog(&cfg.models.store_dir);
        assert!(cat.models.iter().any(|e| e.name == "tiny-qwen3" && e.verified));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn wrong_local_hash_is_rejected() {
        let dir = std::env::temp_dir().join(format!("tai-bad-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let cfg = Config::loopback(dir.clone());
        fs::create_dir_all(&cfg.models.store_dir).unwrap();
        let gguf = dir.join("tiny.gguf");
        write_tiny_qwen3(&gguf).unwrap();
        let err = add_local(&cfg, "tiny", &gguf, Some(&"ab".repeat(32)))
            .unwrap_err()
            .to_string();
        assert!(err.contains("does not match"), "{err}");
        let _ = fs::remove_dir_all(&dir);
    }
}
