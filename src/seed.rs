//! Compute seed: pinned stored models, fixed opcodes, result-hold ring, lease expiry.

use crate::allowlist::{check_frame, check_work_opcode, opcode_is_pure_gemm};
use crate::backend::{execute, gemv_b};
use crate::catalog::{self, MANIFEST_PIECE};
use crate::config::Config;
use crate::frame::{Frame, FrameType};
use crate::identity::Identity;
use crate::messages::{
    json_payload, AuditChallenge, AuditProof, CacheMiss, Cancel, CapabilityDescriptor, ModelPiece,
    ModelPieceRequest, StoredModelAd, WorkResult, WorkUnit,
};
use crate::models::{load_fixture_weights, read_manifest, verify_piece, ModelManifest};
use crate::link::PeerLink;
use crate::noise::{NoiseIo, Session};
use crate::nodemon::now_ms;
use crate::quic::{self, QuicSession};
use crate::qwen::{execute_qwen, QwenModel};
use anyhow::{bail, Result};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use tokio::sync::Mutex;
use tracing::{info, warn};

#[derive(Clone)]
struct Held {
    result: WorkResult,
    stored_ms: u64,
}

pub struct SeedState {
    pub cfg: Config,
    pub identity: Identity,
    pub models: HashMap<String, (ModelManifest, Vec<f32>, PathBuf)>,
    pub gguf: HashMap<String, (ModelManifest, PathBuf)>,
    loaded: HashMap<String, Arc<QwenModel>>,
    hold: HashMap<([u8; 16], u64), Held>,
    pub cancelled: HashMap<([u8; 16], u64), u16>,
    pub used_ram_mb: u32,
    pub gpu: crate::gpu::GpuReservation,
}

impl SeedState {
    pub fn load(cfg: Config, identity: Identity) -> Result<Self> {
        let gpu = crate::gpu::local_reservation(&cfg);
        let mut state = Self {
            cfg,
            identity,
            models: HashMap::new(),
            gguf: HashMap::new(),
            loaded: HashMap::new(),
            hold: HashMap::new(),
            cancelled: HashMap::new(),
            used_ram_mb: 0,
            gpu,
        };
        state.reload_models()?;
        Ok(state)
    }

    /// Re-read verified stored models. Unverified files are not advertised.
    pub fn reload_models(&mut self) -> Result<()> {
        let previous: HashMap<String, String> = self
            .gguf
            .iter()
            .map(|(name, (manifest, _))| (name.clone(), manifest.model_id_hex()))
            .collect();
        self.models.clear();
        self.gguf.clear();
        let fixture_dir = self.cfg.models.store_dir.join("tiny-open-v1");
        if fixture_dir.join("manifest.json").exists() {
            let (m, w) = load_fixture_weights(&fixture_dir)?;
            self.models.insert("tiny-open-v1".into(), (m, w, fixture_dir));
        }
        let _ = catalog::ensure_pinned_manifests(&self.cfg);
        for (name, manifest, dir) in catalog::verified_models(&self.cfg.models.store_dir)? {
            if name == "tiny-open-v1" {
                continue;
            }
            let file = manifest
                .files
                .first()
                .map(|f| dir.join(&f.path))
                .unwrap_or_else(|| dir.clone());
            if previous.get(&name) != Some(&manifest.model_id_hex()) {
                info!(
                    "verified stored model {} id={} precision={}",
                    name,
                    manifest.model_id_hex(),
                    manifest.precision
                );
            }
            self.gguf.insert(name, (manifest, file));
        }
        Ok(())
    }

    pub fn descriptor(&self) -> CapabilityDescriptor {
        let mut stored = Vec::new();
        for (name, (m, _, _)) in &self.models {
            stored.push(StoredModelAd {
                model_id_hex: m.model_id_hex(),
                name: name.clone(),
                precision: m.precision.clone(),
                content_hash_hex: m.content_hash.clone(),
                hot_in_memory: true,
                bytes: m.files.iter().map(|f| f.bytes).sum(),
            });
        }
        for (name, (m, _)) in &self.gguf {
            stored.push(StoredModelAd {
                model_id_hex: m.model_id_hex(),
                name: name.clone(),
                precision: m.precision.clone(),
                content_hash_hex: m.content_hash.clone(),
                hot_in_memory: self.loaded.contains_key(name),
                bytes: m.files.iter().map(|f| f.bytes).sum(),
            });
        }
        CapabilityDescriptor {
            node_id: self.identity.node_id(),
            ed25519_public: self.identity.public_hex(),
            role: self.cfg.node.role.clone(),
            hostname: self.cfg.node.hostname.clone(),
            gpu_model: self.gpu.name.clone(),
            vram_mb: self.gpu.total_mb,
            ram_mb: self.cfg.resources.ram_mb,
            sustained_tflops_x10: if self.gpu.usable() { 700 } else { 1 },
            reserved_vram_mb: self.gpu.reserved_mb,
            reserved_ram_mb: self.cfg.resources.reserved_ram_mb,
            used_reserved_vram_mb: self.gpu.used_reserved_mb,
            free_reserved_vram_mb: self.gpu.free_reserved_mb(),
            vram_free_mb: self.gpu.free_mb,
            stored_models: stored,
            protocol_version: 1,
            trust_score: 100,
            temperature_c: 40,
            idle: true,
            listen_host: self.cfg.node.hostname.clone(),
            data_port: self.cfg.network.data_port,
            usage_port: self.cfg.network.usage_port,
            rtt_ms_ema: 1,
            uplink_mbps_ema: 1000,
            downlink_mbps_ema: 1000,
            relay_route: if self.cfg.network.relay_enabled {
                self.cfg.network.relay_addr.clone()
            } else {
                String::new()
            },
        }
    }

    fn model_by_id(&self, id: &[u8; 32]) -> Option<&(ModelManifest, Vec<f32>, PathBuf)> {
        self.models.values().find(|(m, _, _)| m.model_id() == *id)
    }

    fn gguf_by_id(&self, id: &[u8; 32]) -> Option<(String, ModelManifest, PathBuf)> {
        for (name, (m, path)) in &self.gguf {
            if m.model_id() == *id {
                return Some((name.clone(), m.clone(), path.clone()));
            }
        }
        None
    }

    /// Re-detect the GPU and shrink or clear the reservation when available VRAM changed.
    pub fn refresh_gpu(&mut self) {
        let used = self.gpu.used_reserved_mb;
        let mut next = crate::gpu::local_reservation(&self.cfg);
        if next.usable() && used <= next.reserved_mb {
            next.used_reserved_mb = used;
        } else if used > 0 {
            self.loaded.clear();
            next.used_reserved_mb = 0;
        }
        self.gpu = next;
    }

    fn qwen(&mut self, name: &str, path: &PathBuf) -> Result<Arc<QwenModel>> {
        if let Some(m) = self.loaded.get(name) {
            return Ok(m.clone());
        }
        let mut loaded = QwenModel::load(path)?;
        if self.gpu.usable() {
            loaded.enable_gpu(self.gpu.reserved_mb);
            if loaded.weight_bytes() > 0 {
                let used = (loaded.weight_bytes().div_ceil(1024 * 1024) as u32).min(self.gpu.reserved_mb);
                self.gpu.used_reserved_mb = self.gpu.used_reserved_mb.max(used);
            }
        }
        let model = Arc::new(loaded);
        self.loaded.insert(name.to_string(), model.clone());
        Ok(model)
    }
}

pub async fn serve(state: Arc<Mutex<SeedState>>) -> Result<()> {
    let (bind, port, identity, peers) = {
        let s = state.lock().await;
        let peers = s
            .cfg
            .network
            .peers
            .iter()
            .map(|p| (p.host.clone(), p.data_port))
            .collect::<Vec<_>>();
        (
            s.cfg.network.bind.clone(),
            s.cfg.network.data_port,
            s.identity.clone(),
            peers,
        )
    };
    let endpoint = quic::serve_endpoint(&bind, port, &peers).await?;
    info!("seed QUIC data plane on {port}");
    loop {
        let session = match quic::accept(&endpoint, &identity).await {
            Ok(s) => s,
            Err(e) => {
                warn!("seed QUIC accept: {e:#}");
                continue;
            }
        };
        let state = state.clone();
        tokio::spawn(async move {
            if let Err(e) = handle_quic(session, state).await {
                warn!("seed QUIC session: {e:#}");
            }
        });
    }
}

pub async fn handle<S: NoiseIo>(
    stream: S,
    identity: Identity,
    state: Arc<Mutex<SeedState>>,
) -> Result<()> {
    let mut session = Session::accept_io(stream, &identity).await?;
    handle_noise(&mut session, state).await
}

async fn handle_noise<S: NoiseIo>(
    session: &mut Session<S>,
    state: Arc<Mutex<SeedState>>,
) -> Result<()> {
    loop {
        let frame = match session.recv_frame().await {
            Ok(f) => f,
            Err(_) => break,
        };
        if let Err(e) = check_frame(&frame) {
            warn!("allowlist reject: {e}");
            continue;
        }
        match frame.frame_type {
            FrameType::WorkUnit => {
                let wu = WorkUnit::decode(&frame.payload)?;
                if check_work_opcode(wu.opcode).is_err() {
                    warn!("opcode {} rejected", wu.opcode);
                    continue;
                }
                let reply = run_work(&state, wu).await?;
                session.send_frame(&reply).await?;
            }
            FrameType::AuditChallenge => {
                let ch = AuditChallenge::decode(&frame.payload)?;
                let proof = run_audit(&state, ch).await?;
                session.send_frame(&proof).await?;
            }
            FrameType::CancelReassign => {
                let c = Cancel::decode(&frame.payload)?;
                let mut s = state.lock().await;
                s.cancelled.insert(c.idkey.dedup_key(), c.idkey.attempt_no);
                s.hold.remove(&c.idkey.dedup_key());
            }
            FrameType::ModelPieceRequest => {
                let req = ModelPieceRequest::decode(&frame.payload)?;
                let piece = serve_piece(&state, req).await;
                session
                    .send_frame(&Frame::new(FrameType::ModelPiece, piece.encode()))
                    .await?;
            }
            FrameType::HelloRegister => {
                let cap = state.lock().await.descriptor();
                session
                    .send_frame(&Frame::new(FrameType::HelloRegister, json_payload(&cap)))
                    .await?;
            }
            _ => warn!("seed ignored {:?}", frame.frame_type),
        }
        expire_holds(&state).await;
    }
    Ok(())
}

pub async fn handle_quic(session: QuicSession, state: Arc<Mutex<SeedState>>) -> Result<()> {
    // A direct QUIC session is accepted only from a key the user marked trusted.
    let trusted = {
        let s = state.lock().await;
        s.cfg.trust.key_trusted(&hex::encode(session.peer_ed25519))
    };
    if !trusted {
        bail!("direct QUIC path refused: peer key is not trusted");
    }
    handle_frames(PeerLink::Quic(session), state).await
}

async fn handle_frames(mut session: PeerLink, state: Arc<Mutex<SeedState>>) -> Result<()> {
    loop {
        let frame = match session.recv_frame().await {
            Ok(f) => f,
            Err(_) => break,
        };
        if let Err(e) = check_frame(&frame) {
            warn!("allowlist reject: {e}");
            continue;
        }
        match frame.frame_type {
            FrameType::WorkUnit => {
                let wu = WorkUnit::decode(&frame.payload)?;
                if check_work_opcode(wu.opcode).is_err() {
                    warn!("opcode {} rejected", wu.opcode);
                    continue;
                }
                let reply = run_work(&state, wu).await?;
                session.send_frame(&reply).await?;
            }
            FrameType::AuditChallenge => {
                let ch = AuditChallenge::decode(&frame.payload)?;
                let proof = run_audit(&state, ch).await?;
                session.send_frame(&proof).await?;
            }
            FrameType::CancelReassign => {
                let c = Cancel::decode(&frame.payload)?;
                let mut s = state.lock().await;
                s.cancelled.insert(c.idkey.dedup_key(), c.idkey.attempt_no);
                s.hold.remove(&c.idkey.dedup_key());
            }
            FrameType::ModelPieceRequest => {
                let req = ModelPieceRequest::decode(&frame.payload)?;
                let piece = serve_piece(&state, req).await;
                session
                    .send_frame(&Frame::new(FrameType::ModelPiece, piece.encode()))
                    .await?;
            }
            FrameType::HelloRegister => {
                let cap = state.lock().await.descriptor();
                session
                    .send_frame(&Frame::new(FrameType::HelloRegister, json_payload(&cap)))
                    .await?;
            }
            _ => warn!("seed ignored {:?}", frame.frame_type),
        }
        expire_holds(&state).await;
    }
    Ok(())
}

async fn run_work(state: &Arc<Mutex<SeedState>>, wu: WorkUnit) -> Result<Frame> {
    let mut s = state.lock().await;
    let key = wu.idkey.dedup_key();
    if let Some(held) = s.hold.get(&key) {
        return Ok(result_frame(&held.result));
    }
    let fixture = s.model_by_id(&wu.model_id).cloned();
    let gguf = s.gguf_by_id(&wu.model_id);
    if fixture.is_none() && gguf.is_none() {
        drop(s);
        let _ = fetch_missing_model(state, wu.model_id).await;
        let s = state.lock().await;
        if s.model_by_id(&wu.model_id).is_none() && s.gguf_by_id(&wu.model_id).is_none() {
            let miss = CacheMiss {
                idkey: wu.idkey.clone(),
                model_id: wu.model_id,
            };
            return Ok(Frame::new(FrameType::CacheMiss, miss.encode()));
        }
        drop(s);
        return Box::pin(run_work(state, wu)).await;
    }
    let free = s
        .cfg
        .resources
        .reserved_ram_mb
        .saturating_sub(s.used_ram_mb);
    if free == 0 && s.cfg.resources.reserved_ram_mb > 0 {
        bail!("no free reserved RAM");
    }
    s.used_ram_mb = s.used_ram_mb.saturating_add(1);
    let qwen = if let Some((name, manifest, path)) = gguf {
        if manifest.architecture_id != "qwen3" {
            drop(s);
            let result = WorkResult {
                idkey: wu.idkey.clone(),
                status: 1,
                error_code: 1,
                dtype: 0,
                shape: vec![],
                output: format!(
                    "stored architecture {} is advertised but this runtime executes qwen3 layer ranges",
                    manifest.architecture_id
                )
                .into_bytes(),
            };
            return Ok(result_frame(&result));
        }
        match s.qwen(&name, &path) {
            Ok(model) => Some((manifest, model)),
            Err(e) => {
                s.used_ram_mb = s.used_ram_mb.saturating_sub(1);
                let result = WorkResult {
                    idkey: wu.idkey.clone(),
                    status: 1,
                    error_code: 1,
                    dtype: 0,
                    shape: vec![],
                    output: e.to_string().into_bytes(),
                };
                return Ok(result_frame(&result));
            }
        }
    } else {
        None
    };
    drop(s);
    let out = if let Some((manifest, model)) = qwen {
        execute_qwen(
            &model,
            &manifest,
            wu.opcode,
            wu.layer_start,
            wu.layer_end,
            &wu.shape,
            &wu.input,
        )
    } else if let Some((manifest, weights, _)) = fixture {
        execute(
            &manifest,
            &weights,
            wu.opcode,
            wu.layer_start,
            wu.layer_end,
            &wu.shape,
            &wu.input,
        )
    } else {
        unreachable!()
    };
    let mut s = state.lock().await;
    s.used_ram_mb = s.used_ram_mb.saturating_sub(1);
    let result = match out {
        Ok(t) => WorkResult {
            idkey: wu.idkey.clone(),
            status: 0,
            error_code: 0,
            dtype: t.dtype,
            shape: t.shape,
            output: t.data,
        },
        Err(e) => WorkResult {
            idkey: wu.idkey.clone(),
            status: 1,
            error_code: 1,
            dtype: 0,
            shape: vec![],
            output: e.to_string().into_bytes(),
        },
    };
    s.hold.insert(
        key,
        Held {
            result: result.clone(),
            stored_ms: now_ms(),
        },
    );
    Ok(result_frame(&result))
}

async fn fetch_missing_model(state: &Arc<Mutex<SeedState>>, model_id: [u8; 32]) -> Result<()> {
    let (cfg, identity) = {
        let s = state.lock().await;
        (s.cfg.clone(), s.identity.clone())
    };
    let id_hex = hex::encode(model_id);
    // The work unit names the model ID. A peer manifest is accepted only when that ID matches.
    let manifest = catalog::fetch_manifest_for_id(&cfg, &identity, &id_hex).await?;
    if manifest.model_id() != model_id {
        bail!("fetched manifest does not match the requested model ID");
    }
    let name = format!("fetched-{}", &id_hex[..12]);
    catalog::fetch_from_seeds(&cfg, &identity, &name, &manifest.content_hash, Some(&id_hex)).await?;
    state.lock().await.reload_models()?;
    Ok(())
}

fn result_frame(result: &WorkResult) -> Frame {
    let mut f = Frame::new(FrameType::WorkResult, result.encode());
    f.job_id = result.idkey.header_job_id();
    f.block_id = result.idkey.header_block_id();
    f
}

async fn run_audit(state: &Arc<Mutex<SeedState>>, ch: AuditChallenge) -> Result<Frame> {
    let s = state.lock().await;
    let Some((manifest, weights, _)) = s.model_by_id(&ch.model_id) else {
        let miss = CacheMiss {
            idkey: ch.idkey.clone(),
            model_id: ch.model_id,
        };
        return Ok(Frame::new(FrameType::CacheMiss, miss.encode()));
    };
    let vector = if opcode_is_pure_gemm(ch.opcode) {
        let n = manifest.architecture.hidden_size as usize;
        let k = n;
        let r = crate::verify::rademacher(&ch.seed, n, ch.round);
        let b = &weights[..(k * n).min(weights.len())];
        let v = gemv_b(b, &r, k, n);
        crate::models::f32_slice_to_bytes(&v)
    } else {
        Vec::new()
    };
    let proof = AuditProof {
        idkey: ch.idkey,
        round: ch.round,
        vector,
    };
    Ok(Frame::new(FrameType::AuditProof, proof.encode()))
}

async fn serve_piece(state: &Arc<Mutex<SeedState>>, req: ModelPieceRequest) -> ModelPiece {
    let s = state.lock().await;
    let found = catalog::find_verified(&s.cfg.models.store_dir, &req.model_hash).or_else(|| {
        s.models.values().find_map(|(m, _, dir)| {
            if m.model_id() == req.model_hash || catalog::content_hash_bytes(m) == req.model_hash {
                Some((m.clone(), dir.clone()))
            } else {
                None
            }
        })
    });
    let Some((manifest, dir)) = found else {
        return refused(&req);
    };
    if req.piece_index == MANIFEST_PIECE {
        let data = serde_json::to_vec(&manifest).unwrap_or_default();
        return ModelPiece {
            model_hash: req.model_hash,
            piece_index: req.piece_index,
            refused: data.is_empty(),
            piece_hash: manifest.model_id(),
            data,
        };
    }
    let Some(file) = manifest.files.first() else {
        return refused(&req);
    };
    let path = dir.join(&file.path);
    let ps = manifest.piece_size as usize;
    let start = req.piece_index as usize * ps;
    let Ok(meta) = std::fs::metadata(&path) else {
        return refused(&req);
    };
    if start as u64 >= meta.len() {
        return refused(&req);
    }
    let end = ((start + ps) as u64).min(meta.len()) as usize;
    let mut slice = vec![0u8; end - start];
    let read_ok = (|| -> std::io::Result<()> {
        use std::io::{Read, Seek, SeekFrom};
        let mut f = std::fs::File::open(&path)?;
        f.seek(SeekFrom::Start(start as u64))?;
        f.read_exact(&mut slice)?;
        Ok(())
    })();
    if read_ok.is_err() {
        return refused(&req);
    }
    let expected = file
        .piece_hashes
        .get(req.piece_index as usize)
        .cloned()
        .unwrap_or_default();
    if !verify_piece(&slice, &expected) {
        return refused(&req);
    }
    let mut piece_hash = [0u8; 32];
    if let Ok(raw) = hex::decode(&expected) {
        if raw.len() == 32 {
            piece_hash.copy_from_slice(&raw);
        }
    }
    ModelPiece {
        model_hash: req.model_hash,
        piece_index: req.piece_index,
        refused: false,
        piece_hash,
        data: slice,
    }
}

fn refused(req: &ModelPieceRequest) -> ModelPiece {
    ModelPiece {
        model_hash: req.model_hash,
        piece_index: req.piece_index,
        refused: true,
        piece_hash: [0u8; 32],
        data: vec![],
    }
}

async fn expire_holds(state: &Arc<Mutex<SeedState>>) {
    let mut s = state.lock().await;
    let ttl = s.cfg.placeholders.result_hold_secs * 1000;
    let now = now_ms();
    s.hold.retain(|_, h| now.saturating_sub(h.stored_ms) < ttl);
}

pub fn install_fixture(cfg: &Config) -> Result<ModelManifest> {
    let dir = cfg.models.store_dir.join("tiny-open-v1");
    crate::models::write_fixture_model(&dir)
}

pub fn try_read_manifest(dir: &PathBuf) -> Result<ModelManifest> {
    read_manifest(dir)
}
