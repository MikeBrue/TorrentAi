//! Requester TCP agent: non-blocking chunk states, dispatch, verify, hedge, reassemble.

use crate::allowlist::opcode_is_pure_gemm;
use crate::backend::estimate_flops;
use crate::catalog;
use crate::config::Config;
use crate::coordinator;
use crate::debt::DebtCounter;
use crate::discovery;
use crate::frame::{Frame, FrameType};
use crate::identity::Identity;
use crate::idkey::WorkIdKey;
use crate::journal::Journal;
use crate::messages::{
    json_decode, AuditChallenge, CapabilityDescriptor, WorkResult, WorkUnit,
};
use crate::models::{bytes_to_f32, load_fixture_weights, ModelManifest};
use crate::noise::Session;
use crate::parser::{parse_request, recompose, ParsedJob};
use crate::qwen::{execute_qwen, QwenModel};
use crate::relay::RelayClient;
use std::sync::Arc;
use crate::splitter::{split, Chunk};
use crate::trust::{seed_allowed_for_job, TrustRecord};
use crate::verify::{freivalds_local, spot_check};
use anyhow::{anyhow, bail, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use tokio::sync::Mutex;
use tracing::{info, warn};
use uuid::Uuid;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ChunkState {
    Queued,
    InFlight,
    BlockedDep,
    BlockedCacheMiss,
    BlockedBackpressure,
    BlockedTimeout,
    Verifying,
    Done,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct JobRecord {
    pub job_id: String,
    pub parsed: ParsedJob,
    pub states: HashMap<String, u32>,
    pub result: Option<String>,
    pub error: Option<String>,
    pub done: bool,
}

pub struct LoadedJobModel {
    pub manifest: ModelManifest,
    pub fixture: Option<Vec<f32>>,
    pub qwen: Option<Arc<QwenModel>>,
}

impl LoadedJobModel {
    fn execute(&self, chunk: &Chunk) -> Result<crate::backend::TensorOut> {
        if let Some(model) = &self.qwen {
            execute_qwen(
                model,
                &self.manifest,
                chunk.opcode,
                chunk.layer_start,
                chunk.layer_end,
                &chunk.shape,
                &chunk.input,
            )
        } else if let Some(weights) = &self.fixture {
            crate::backend::execute(
                &self.manifest,
                weights,
                chunk.opcode,
                chunk.layer_start,
                chunk.layer_end,
                &chunk.shape,
                &chunk.input,
            )
        } else {
            bail!("model is not loaded")
        }
    }
}

pub struct Requester {
    pub cfg: Config,
    pub identity: Identity,
    pub debt: Mutex<DebtCounter>,
    pub jobs: Mutex<HashMap<String, JobRecord>>,
    pub trust: Mutex<HashMap<String, TrustRecord>>,
    pub remote_chunks: AtomicU64,
    pub local_chunks: AtomicU64,
    relay: Mutex<Option<Arc<RelayClient>>>,
}

impl Requester {
    pub fn new(cfg: Config, identity: Identity) -> Self {
        Self {
            debt: Mutex::new(DebtCounter::new(1_000_000.0)),
            jobs: Mutex::new(HashMap::new()),
            trust: Mutex::new(HashMap::new()),
            remote_chunks: AtomicU64::new(0),
            local_chunks: AtomicU64::new(0),
            relay: Mutex::new(None),
            cfg,
            identity,
        }
    }

    pub async fn submit(&self, raw: &str, sensitive: bool, model_override: Option<&str>) -> Result<String> {
        let mut parsed = parse_request(raw, sensitive, &self.cfg.parser)?;
        if let Some(m) = model_override {
            parsed.model = m.to_string();
        }
        let job_uuid = Uuid::now_v7();
        let job_id = job_uuid.to_string();
        self.jobs.lock().await.insert(
            job_id.clone(),
            JobRecord {
                job_id: job_id.clone(),
                parsed: parsed.clone(),
                states: HashMap::new(),
                result: None,
                error: None,
                done: false,
            },
        );
        let outcome = self.run_job(job_uuid, parsed).await;
        let mut jobs = self.jobs.lock().await;
        if let Some(rec) = jobs.get_mut(&job_id) {
            match outcome {
                Ok(text) => {
                    rec.result = Some(text);
                    rec.done = true;
                }
                Err(e) => {
                    rec.error = Some(e.to_string());
                    rec.done = true;
                }
            }
        }
        Ok(job_id)
    }

    async fn run_job(&self, job_uuid: Uuid, parsed: ParsedJob) -> Result<String> {
        self.ensure_job_model(&parsed.model).await?;
        let loaded = self.load_job_model(&parsed.model)?;
        let manifest = loaded.manifest.clone();
        let chunks = split(&parsed, &manifest, &self.cfg.placeholders);
        info!(
            "job {} parsed as {} / {} into {} chunks",
            job_uuid,
            parsed.job_type,
            parsed.model,
            chunks.len()
        );
        let journal = Journal::open(&self.cfg.node.data_dir.join("journal"))?;
        let mut done: HashMap<u64, Vec<u8>> = HashMap::new();
        for (jid, cid, bytes) in journal.replay()? {
            if jid == *job_uuid.as_bytes() {
                done.insert(cid, bytes);
            }
        }

        let seeds = self.discover(&parsed.model).await.unwrap_or_default();
        let mut outputs_in_order: Vec<(u32, u16, Vec<u8>)> = Vec::new();

        for chunk in &chunks {
            if chunk.parents.iter().any(|p| !done.contains_key(p)) {
                bail!("parent missing for chunk {}", chunk.chunk_id.pack());
            }
            if let Some(prev) = done.get(&chunk.chunk_id.pack()) {
                outputs_in_order.push((chunk.slice_idx, chunk.chunk_id.stage_idx, prev.clone()));
                continue;
            }
            let bytes = self
                .dispatch_chunk(job_uuid, chunk, &loaded, &seeds, parsed.sensitive)
                .await?;
            journal.append(job_uuid.as_bytes(), chunk.chunk_id.pack(), &bytes)?;
            done.insert(chunk.chunk_id.pack(), bytes.clone());
            outputs_in_order.push((chunk.slice_idx, chunk.chunk_id.stage_idx, bytes));
        }

        outputs_in_order.sort_by_key(|(slice, stage, _)| (*slice, *stage));
        // Reassemble: keep the last stage of each batch slice.
        let mut last_by_slice: HashMap<u32, Vec<u8>> = HashMap::new();
        for (slice, _stage, bytes) in outputs_in_order {
            last_by_slice.insert(slice, bytes);
        }
        let mut slices: Vec<_> = last_by_slice.into_iter().collect();
        slices.sort_by_key(|(s, _)| *s);
        let pieces: Vec<Vec<u8>> = slices.into_iter().map(|(_, b)| b).collect();
        Ok(recompose(&parsed, &pieces))
    }

    async fn ensure_job_model(&self, name: &str) -> Result<()> {
        if name == "tiny-open-v1" {
            return Ok(());
        }
        let dir = self.cfg.models.store_dir.join(name);
        if dir.join("manifest.json").exists()
            && crate::models::verify_stored_model(&dir, None).is_ok()
        {
            return Ok(());
        }
        let mut hash = self
            .cfg
            .models
            .seed_models
            .iter()
            .find(|p| p.name == name)
            .map(|p| p.sha256.clone());
        if hash.is_none() {
            if let Ok(seeds) = self.discover(name).await {
                for seed in seeds {
                    if let Some(ad) = seed.stored_models.iter().find(|m| m.name == name) {
                        hash = Some(ad.content_hash_hex.clone());
                        break;
                    }
                }
            }
        }
        catalog::ensure_named_model(&self.cfg, &self.identity, name, hash.as_deref()).await?;
        Ok(())
    }

    fn load_job_model(&self, name: &str) -> Result<LoadedJobModel> {
        let _ = catalog::ensure_pinned_manifests(&self.cfg);
        if name == "tiny-open-v1" {
            let dir = self.cfg.models.store_dir.join("tiny-open-v1");
            let (m, w) = load_fixture_weights(&dir)?;
            return Ok(LoadedJobModel {
                manifest: m,
                fixture: Some(w),
                qwen: None,
            });
        }
        let dir = self.cfg.models.store_dir.join(name);
        if !dir.join("manifest.json").exists() {
            bail!(
                "model {name} is not stored and verified on this node. Add it with `torrentai models add` or `torrentai models seed` before naming it in a job"
            );
        }
        let manifest = crate::models::verify_stored_model(&dir, None)?;
        if manifest.architecture_id == "torrentai.fixture.v1" {
            let (m, w) = load_fixture_weights(&dir)?;
            return Ok(LoadedJobModel {
                manifest: m,
                fixture: Some(w),
                qwen: None,
            });
        }
        if manifest.architecture_id != "qwen3" {
            bail!(
                "stored model {name} uses architecture {}; this runtime executes qwen3 and the fixture",
                manifest.architecture_id
            );
        }
        let file = dir.join(&manifest.files[0].path);
        let mut qwen = QwenModel::load(&file)?;
        let reservation = crate::gpu::local_reservation(&self.cfg);
        if reservation.usable() {
            qwen.enable_gpu(reservation.reserved_mb);
        }
        Ok(LoadedJobModel {
            manifest,
            fixture: None,
            qwen: Some(std::sync::Arc::new(qwen)),
        })
    }

    async fn discover(&self, model: &str) -> Result<Vec<CapabilityDescriptor>> {
        let host = self.cfg.network.coordinator.clone();
        let port = self.cfg.network.coordinator_port;
        let mut found = match coordinator::lookup(&host, port, &self.identity, model).await {
            Ok(v) if !v.is_empty() => v,
            Ok(_) => coordinator::lookup(&host, port, &self.identity, "")
                .await
                .unwrap_or_default(),
            Err(e) => {
                warn!("coordinator lookup failed: {e:#}");
                vec![]
            }
        };
        if found.is_empty() {
            match discovery::pull_from_bootstrap(&self.cfg, &self.identity, &[]).await {
                Ok(anns) => {
                    for ann in anns {
                        if discovery::verify_announcement(&ann).is_err() {
                            continue;
                        }
                        let desc = discovery::descriptor_from_announcement(&ann);
                        if model.is_empty()
                            || desc.stored_models.iter().any(|m| {
                                m.model_id_hex == model || m.name == model
                            })
                        {
                            found.push(desc);
                        }
                    }
                }
                Err(e) => {
                    warn!("discovery pull failed, local jobs continue: {e:#}");
                }
            }
        }
        Ok(found)
    }

    async fn dispatch_chunk(
        &self,
        job: Uuid,
        chunk: &Chunk,
        loaded: &LoadedJobModel,
        seeds: &[CapabilityDescriptor],
        sensitive: bool,
    ) -> Result<Vec<u8>> {
        let manifest = &loaded.manifest;
        let debt_level = self.debt.lock().await.level(&self.cfg.placeholders);
        let local = chunk.local_only
            || seeds.is_empty()
            || matches!(debt_level, crate::debt::DebtLevel::LocalOnly);

        if local {
            return self.run_local(chunk, loaded);
        }

        let model_id = manifest.model_id();
        let eligible: Vec<&CapabilityDescriptor> = seeds
            .iter()
            .filter(|s| s.node_id != self.identity.node_id())
            .filter(|s| {
                s.stored_models
                    .iter()
                    .any(|m| m.model_id_hex == hex::encode(model_id))
            })
            .filter(|s| {
                let trusted = self.is_trusted_seed(s);
                seed_allowed_for_job(sensitive, trusted, debt_level)
            })
            .filter(|s| self.path_available(s))
            .collect();

        if eligible.is_empty() {
            return self.run_local(chunk, loaded);
        }

        let primary = eligible[0];
        let mut attempt = 0u16;
        let expected = std::time::Duration::from_millis(1500);
        let result = tokio::time::timeout(
            expected.mul_f32(1.5),
            self.remote_exec(primary, job, chunk, manifest, attempt),
        )
        .await;

        let remote = match result {
            Ok(Ok(r)) => r,
            Ok(Err(e)) => {
                warn!("primary seed failed: {e:#}; trying hedge or local");
                if eligible.len() > 1 {
                    attempt = 1;
                    self.remote_exec(eligible[1], job, chunk, manifest, attempt)
                        .await?
                } else {
                    return self.run_local(chunk, loaded);
                }
            }
            Err(_) => {
                // Straggler hedge at 1.5x expected wall time.
                if eligible.len() > 1 {
                    attempt = 1;
                    match self
                        .remote_exec(eligible[1], job, chunk, manifest, attempt)
                        .await
                    {
                        Ok(r) => r,
                        Err(_) => return self.run_local(chunk, loaded),
                    }
                } else {
                    return self.run_local(chunk, loaded);
                }
            }
        };

        if remote.status != 0 {
            bail!(
                "seed error: {}",
                String::from_utf8_lossy(&remote.output)
            );
        }

        self.verify_remote(chunk, loaded, &remote, primary)
            .await?;
        let flops = estimate_flops(
            chunk.opcode,
            &chunk.shape,
            chunk.layer_end.saturating_sub(chunk.layer_start),
            manifest.architecture.hidden_size,
        );
        let _ = manifest;
        self.debt.lock().await.record_received(flops);
        self.remote_chunks.fetch_add(1, Ordering::Relaxed);
        info!(
            "verified remote chunk {} from {}",
            chunk.chunk_id.pack(),
            primary.node_id
        );
        Ok(remote.output)
    }

    fn run_local(&self, chunk: &Chunk, loaded: &LoadedJobModel) -> Result<Vec<u8>> {
        let out = loaded.execute(chunk)?;
        // Self-work does not count toward the debt match.
        self.debt.try_lock().ok().map(|mut d| d.record_self_work(1.0));
        self.local_chunks.fetch_add(1, Ordering::Relaxed);
        Ok(out.data)
    }

    async fn remote_exec(
        &self,
        seed: &CapabilityDescriptor,
        job: Uuid,
        chunk: &Chunk,
        manifest: &ModelManifest,
        attempt: u16,
    ) -> Result<WorkResult> {
        let mut last_err = None;
        for _ in 0..3 {
            match self
                .remote_exec_once(seed, job, chunk, manifest, attempt)
                .await
            {
                Ok(r) => return Ok(r),
                Err(e) => {
                    last_err = Some(e);
                    tokio::time::sleep(std::time::Duration::from_millis(50)).await;
                }
            }
        }
        Err(last_err.unwrap_or_else(|| anyhow!("remote exec failed")))
    }

    async fn remote_exec_once(
        &self,
        seed: &CapabilityDescriptor,
        job: Uuid,
        chunk: &Chunk,
        manifest: &ModelManifest,
        attempt: u16,
    ) -> Result<WorkResult> {
        let want = parse_key(&seed.ed25519_public)?;
        let mut cfg = self.cfg.clone();
        if (cfg.network.relay_addr.is_empty() || !cfg.network.relay_enabled)
            && !seed.relay_route.is_empty()
        {
            cfg.network.relay_enabled = true;
            cfg.network.relay_addr = seed.relay_route.clone();
        }
        // Discovery does not supply a home IP. A trusted peer may still use a configured peer host.
        let (host, port) = if !seed.listen_host.is_empty() {
            (seed.listen_host.clone(), seed.data_port)
        } else if let Some(peer) = cfg.network.peers.iter().find(|p| {
            !p.ed25519.is_empty() && p.ed25519.eq_ignore_ascii_case(&seed.ed25519_public)
        }) {
            (peer.host.clone(), peer.data_port)
        } else {
            (String::new(), 0)
        };
        let mut relay = self.relay.lock().await;
        let mut link = crate::link::connect_peer(
            &cfg,
            &self.identity,
            &host,
            port,
            Some(want),
            &mut relay,
        )
        .await?;
        drop(relay);
        self.exchange(&mut link, want, job, chunk, manifest, attempt)
            .await
    }

    async fn relay_client(&self) -> Result<Arc<RelayClient>> {
        let mut slot = self.relay.lock().await;
        if let Some(c) = slot.as_ref() {
            return Ok(c.clone());
        }
        let client = RelayClient::connect(&self.cfg.network.relay_addr, self.identity.public_bytes()).await?;
        *slot = Some(client.clone());
        Ok(client)
    }

    async fn exchange(
        &self,
        session: &mut crate::link::PeerLink,
        want: [u8; 32],
        job: Uuid,
        chunk: &Chunk,
        manifest: &ModelManifest,
        attempt: u16,
    ) -> Result<WorkResult> {
        if session.peer_ed25519() != want {
            bail!("seed handshake key does not match the advertised Ed25519 identity");
        }
        let mut idkey = WorkIdKey::new(job, chunk.chunk_id, attempt);
        idkey.input_hash = Some(WorkIdKey::compute_input_hash(
            chunk.opcode,
            &chunk.input,
            &manifest.model_id(),
            chunk.layer_start,
            chunk.layer_end,
        ));
        let wu = WorkUnit {
            idkey: idkey.clone(),
            model_id: manifest.model_id(),
            layer_start: chunk.layer_start,
            layer_end: chunk.layer_end,
            opcode: chunk.opcode,
            dtype: 0,
            shape: chunk.shape.clone(),
            deadline_ms: 10_000,
            lease_ms: (self.cfg.placeholders.lease_secs * 1000) as u32,
            input: chunk.input.clone(),
        };
        let mut frame = Frame::new(FrameType::WorkUnit, wu.encode());
        frame.job_id = idkey.header_job_id();
        frame.block_id = idkey.header_block_id();
        session.send_frame(&frame).await?;
        let reply = session.recv_frame().await?;
        match reply.frame_type {
            FrameType::WorkResult => Ok(WorkResult::decode(&reply.payload)?),
            FrameType::CacheMiss => bail!("CACHE_MISS"),
            other => bail!("unexpected reply {other:?}"),
        }
    }

    async fn verify_remote(
        &self,
        chunk: &Chunk,
        loaded: &LoadedJobModel,
        remote: &WorkResult,
        seed: &CapabilityDescriptor,
    ) -> Result<()> {
        let weights = loaded.fixture.as_deref().unwrap_or(&[]);
        let established = self
            .trust
            .lock()
            .await
            .get(&seed.node_id)
            .map(|t| t.established())
            .unwrap_or(false);
        let rounds = if established { 1 } else { 2 };
        if opcode_is_pure_gemm(chunk.opcode) {
            let a = bytes_to_f32(&chunk.input)?;
            let c = bytes_to_f32(&remote.output)?;
            let m = chunk.shape[0] as usize;
            let k = chunk.shape[1] as usize;
            let n = chunk.shape[2] as usize;
            let b = &weights[..k * n];
            let seed_bytes = remote.idkey.input_hash.unwrap_or([1u8; 32]);
            let ok = freivalds_local(
                &a,
                b,
                &c,
                m,
                k,
                n,
                &seed_bytes,
                rounds,
                self.cfg.placeholders.freivalds_alpha_fp32,
            )?;
            if !ok {
                self.quarantine(&seed.node_id).await;
                bail!("Freivalds check failed");
            }
        } else {
            // Fused chunks: spot-check replication. New seeds are checked at 100%.
            let rate = if established {
                self.cfg.placeholders.established_audit_rate
            } else {
                1.0
            };
            let sample = chunk.chunk_id.pack() % 100;
            if (sample as f64) < rate * 100.0 || !established {
                let local = loaded.execute(chunk)?;
                if !spot_check(&local.data, &remote.output, self.cfg.placeholders.spot_check_alpha)? {
                    self.quarantine(&seed.node_id).await;
                    bail!("fused spot check failed");
                }
            }
        }
        let mut trust = self.trust.lock().await;
        let rec = trust.entry(seed.node_id.clone()).or_insert(TrustRecord {
            name: seed.hostname.clone(),
            ed25519_hex: seed.ed25519_public.clone(),
            manually_trusted: self.is_trusted_seed(seed),
            quarantined: false,
            verified_blocks: 0,
            failed_blocks: 0,
        });
        rec.verified_blocks += 1;
        Ok(())
    }

    async fn quarantine(&self, node_id: &str) {
        let mut trust = self.trust.lock().await;
        if let Some(t) = trust.get_mut(node_id) {
            t.quarantined = true;
            t.failed_blocks += 1;
        }
    }

    fn is_trusted_seed(&self, seed: &CapabilityDescriptor) -> bool {
        // A name, a loopback address, or a tailnet membership does not confer trust.
        self.cfg.trust.key_trusted(&seed.ed25519_public)
    }

    fn path_available(&self, seed: &CapabilityDescriptor) -> bool {
        if self.is_trusted_seed(seed) {
            return true;
        }
        (self.cfg.network.relay_enabled && !self.cfg.network.relay_addr.is_empty())
            || !seed.relay_route.is_empty()
    }

    pub async fn status(&self, job_id: &str) -> Option<JobRecord> {
        self.jobs.lock().await.get(job_id).cloned()
    }

    pub async fn cancel(&self, job_id: &str) -> bool {
        let mut jobs = self.jobs.lock().await;
        if let Some(j) = jobs.get_mut(job_id) {
            j.done = true;
            j.error = Some("cancelled".into());
            true
        } else {
            false
        }
    }
}

pub async fn heartbeat_loop(
    cfg: Config,
    identity: Identity,
    state: Arc<Mutex<crate::seed::SeedState>>,
) {
    let mut sequence = 1u64;
    let mut seen: Vec<String> = Vec::new();
    loop {
        let cap = {
            let mut s = state.lock().await;
            let _ = s.reload_models();
            s.refresh_gpu();
            s.descriptor()
        };
        let _ = coordinator::register(
            &cfg.network.coordinator,
            cfg.network.coordinator_port,
            &identity,
            &cap,
        )
        .await;
        // Advertise the stored-model catalog to NodeMon. Other nodes pick it up from the directory.
        if let Ok(stream) = tokio::net::TcpStream::connect((
            cfg.network.nodemon.as_str(),
            cfg.network.nodemon_port,
        ))
        .await
        {
            if let Ok(mut session) = Session::connect(stream, &identity).await {
                let _ = session
                    .send_frame(&Frame::new(
                        FrameType::HelloRegister,
                        crate::messages::json_payload(&cap),
                    ))
                    .await;
                let _ = session.recv_frame().await;
            }
        }
        let route = discovery::relay_route_for(&cfg);
        let ann = discovery::announcement_from_descriptor(&identity, &cap, &route, sequence);
        sequence = sequence.saturating_add(1);
        match discovery::announce_and_pull(&cfg, &identity, &ann, &seen).await {
            Ok(pulled) => {
                for other in pulled {
                    if let Ok(checked) = discovery::forward_checked(&other) {
                        seen.push(discovery::announcement_id(&checked));
                        // Pass along announcements whose signatures were checked.
                        if let Ok((_entry, mut session)) =
                            discovery::connect_one_bootstrap(&cfg, &identity).await
                        {
                            let _ = discovery::send_announce(&mut session, &checked).await;
                        }
                    }
                }
                seen.push(discovery::announcement_id(&ann));
            }
            Err(e) => {
                warn!("bootstrap discovery failed, local jobs continue: {e:#}");
            }
        }
        let refresh = cfg.placeholders.directory_refresh_secs.max(1);
        let _ = refresh;
        tokio::time::sleep(std::time::Duration::from_secs(discovery::HEARTBEAT_SECS)).await;
    }
}

fn parse_key(hex_key: &str) -> Result<[u8; 32]> {
    let raw = hex::decode(hex_key)?;
    if raw.len() != 32 {
        bail!("ed25519 key must be 32 bytes");
    }
    let mut out = [0u8; 32];
    out.copy_from_slice(&raw);
    Ok(out)
}

// silence unused import if lookup decode path changes
#[allow(dead_code)]
fn _keep() {
    let _ = json_decode::<CapabilityDescriptor>;
    let _ = AuditChallenge {
        idkey: WorkIdKey::new(Uuid::nil(), crate::idkey::ChunkId::new(0, 0, 0), 0),
        seed: [0; 32],
        round: 0,
        model_id: [0; 32],
        layer_start: 0,
        layer_end: 0,
        opcode: 0,
    };
}
