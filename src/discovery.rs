//! Discovery and spread. Meeting points keep a live set of signed announcements.
//! Announcements carry a public key and a relay route. They do not carry a home IP or tensor payloads.

use crate::allowlist::check_frame;
use crate::config::{BootstrapEntry, Config};
use crate::frame::{Frame, FrameType};
use crate::identity::{verify_sig, Identity};
use crate::messages::{json_decode, json_payload, CapabilityDescriptor, StoredModelAd};
use crate::nodemon::now_ms;
use crate::noise::Session;
use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;
use tokio::net::TcpStream;
use tokio::sync::Mutex;
use tracing::{info, warn};

/// Existing NodeMon heartbeat timeout. A live-set entry is dropped after this many milliseconds without a heartbeat.
pub const LIVE_SET_TIMEOUT_MS: u64 = 15_000;
/// Existing node heartbeat interval, also used for announce and pull.
pub const HEARTBEAT_SECS: u64 = 5;
const CONNECT_TIMEOUT: Duration = Duration::from_secs(2);

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Announcement {
    pub ed25519_public: String,
    /// Relay route as host:port. Empty when the node joined through a coordinator and no relay is set.
    pub relay_route: String,
    pub stored_models: Vec<StoredModelAd>,
    pub reserved_vram_mb: u32,
    pub reserved_ram_mb: u32,
    #[serde(default)]
    pub used_reserved_vram_mb: u32,
    #[serde(default)]
    pub free_reserved_vram_mb: u32,
    pub sequence: u64,
    pub timestamp_ms: u64,
    pub signature_hex: String,
}

#[derive(Serialize)]
struct SignBody<'a> {
    ed25519_public: &'a str,
    relay_route: &'a str,
    stored_models: &'a [StoredModelAd],
    reserved_vram_mb: u32,
    reserved_ram_mb: u32,
    used_reserved_vram_mb: u32,
    free_reserved_vram_mb: u32,
    sequence: u64,
    timestamp_ms: u64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct AnnouncePull {
    /// Announcement ids already seen, each `ed25519_public:sequence`. Empty asks for the live set.
    #[serde(default)]
    pub seen: Vec<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct AnnounceList {
    pub announcements: Vec<Announcement>,
}

#[derive(Clone, Debug)]
struct LiveNode {
    announcement: Announcement,
    last_seen_ms: u64,
}

#[derive(Clone, Debug)]
pub struct LiveSet {
    timeout_ms: u64,
    nodes: HashMap<String, LiveNode>,
}

impl Default for LiveSet {
    fn default() -> Self {
        Self::with_timeout_ms(LIVE_SET_TIMEOUT_MS)
    }
}

impl LiveSet {
    pub fn with_timeout_ms(timeout_ms: u64) -> Self {
        Self {
            timeout_ms: timeout_ms.max(1),
            nodes: HashMap::new(),
        }
    }

    pub fn timeout_ms(&self) -> u64 {
        self.timeout_ms
    }

    pub fn expire(&mut self) {
        let now = now_ms();
        let timeout = self.timeout_ms;
        self.nodes
            .retain(|_, n| now.saturating_sub(n.last_seen_ms) < timeout);
    }

    /// Insert a verified announcement. A bad signature is rejected and not stored.
    pub fn accept(&mut self, ann: Announcement) -> Result<()> {
        verify_announcement(&ann)?;
        self.expire();
        let key = ann.ed25519_public.to_ascii_lowercase();
        if let Some(existing) = self.nodes.get(&key) {
            if ann.sequence < existing.announcement.sequence {
                bail!("stale announcement sequence");
            }
        }
        self.nodes.insert(
            key,
            LiveNode {
                announcement: ann,
                last_seen_ms: now_ms(),
            },
        );
        Ok(())
    }

    pub fn unseen(&mut self, seen: &[String]) -> Vec<Announcement> {
        self.expire();
        self.nodes
            .values()
            .filter(|n| {
                let id = announcement_id(&n.announcement);
                !seen.iter().any(|s| s == &id)
            })
            .map(|n| n.announcement.clone())
            .collect()
    }

    pub fn live(&mut self) -> Vec<Announcement> {
        self.expire();
        self.nodes.values().map(|n| n.announcement.clone()).collect()
    }

    pub fn contains_key(&mut self, ed25519_public: &str) -> bool {
        self.expire();
        self.nodes
            .contains_key(&ed25519_public.to_ascii_lowercase())
    }

    pub fn len(&mut self) -> usize {
        self.expire();
        self.nodes.len()
    }
}

pub fn announcement_id(ann: &Announcement) -> String {
    format!("{}:{}", ann.ed25519_public.to_ascii_lowercase(), ann.sequence)
}

fn sign_bytes(ann: &Announcement) -> Vec<u8> {
    let body = SignBody {
        ed25519_public: &ann.ed25519_public,
        relay_route: &ann.relay_route,
        stored_models: &ann.stored_models,
        reserved_vram_mb: ann.reserved_vram_mb,
        reserved_ram_mb: ann.reserved_ram_mb,
        used_reserved_vram_mb: ann.used_reserved_vram_mb,
        free_reserved_vram_mb: ann.free_reserved_vram_mb,
        sequence: ann.sequence,
        timestamp_ms: ann.timestamp_ms,
    };
    serde_json::to_vec(&body).expect("announcement json")
}

pub fn sign_announcement(identity: &Identity, mut ann: Announcement) -> Announcement {
    ann.ed25519_public = identity.public_hex();
    ann.signature_hex = hex::encode(identity.sign(&sign_bytes(&ann)));
    ann
}

pub fn verify_announcement(ann: &Announcement) -> Result<()> {
    reject_home_ip_fields(ann)?;
    let raw = hex::decode(&ann.ed25519_public).context("announcement public key")?;
    if raw.len() != 32 {
        bail!("announcement public key must be 32 bytes");
    }
    let mut pk = [0u8; 32];
    pk.copy_from_slice(&raw);
    let sig_raw = hex::decode(&ann.signature_hex).context("announcement signature")?;
    if sig_raw.len() != 64 {
        bail!("announcement signature must be 64 bytes");
    }
    let mut sig = [0u8; 64];
    sig.copy_from_slice(&sig_raw);
    if !verify_sig(&pk, &sign_bytes(ann), &sig) {
        bail!("announcement signature rejected");
    }
    Ok(())
}

fn reject_home_ip_fields(ann: &Announcement) -> Result<()> {
    let route = ann.relay_route.to_ascii_lowercase();
    if route.contains("listen_host") || route.contains("hostname") {
        bail!("announcement relay route is not a home address field");
    }
    Ok(())
}

/// A node may pass along an announcement only after the signature checks out.
pub fn forward_checked(ann: &Announcement) -> Result<Announcement> {
    verify_announcement(ann)?;
    Ok(ann.clone())
}

pub fn announcement_from_descriptor(
    identity: &Identity,
    cap: &CapabilityDescriptor,
    relay_route: &str,
    sequence: u64,
) -> Announcement {
    sign_announcement(
        identity,
        Announcement {
            ed25519_public: identity.public_hex(),
            relay_route: relay_route.to_string(),
            stored_models: cap.stored_models.clone(),
            reserved_vram_mb: cap.reserved_vram_mb,
            reserved_ram_mb: cap.reserved_ram_mb,
            used_reserved_vram_mb: cap.used_reserved_vram_mb,
            free_reserved_vram_mb: cap.free_reserved_vram_mb,
            sequence,
            timestamp_ms: now_ms(),
            signature_hex: String::new(),
        },
    )
}

pub fn descriptor_from_announcement(ann: &Announcement) -> CapabilityDescriptor {
    let node_id = hex::decode(&ann.ed25519_public)
        .ok()
        .filter(|b| b.len() >= 8)
        .map(|b| hex::encode(&b[..8]))
        .unwrap_or_else(|| ann.ed25519_public.chars().take(16).collect());
    CapabilityDescriptor {
        node_id,
        ed25519_public: ann.ed25519_public.clone(),
        role: "seed".into(),
        hostname: String::new(),
        gpu_model: String::new(),
        vram_mb: 0,
        ram_mb: 0,
        sustained_tflops_x10: 1,
        reserved_vram_mb: ann.reserved_vram_mb,
        reserved_ram_mb: ann.reserved_ram_mb,
        vram_free_mb: 0,
        used_reserved_vram_mb: ann.used_reserved_vram_mb,
        free_reserved_vram_mb: ann.free_reserved_vram_mb,
        stored_models: ann.stored_models.clone(),
        protocol_version: 1,
        trust_score: 0,
        temperature_c: 0,
        idle: true,
        listen_host: String::new(),
        data_port: 0,
        usage_port: 0,
        rtt_ms_ema: 0,
        uplink_mbps_ema: 0,
        downlink_mbps_ema: 0,
        relay_route: ann.relay_route.clone(),
    }
}

pub fn shipped_bootstrap() -> Vec<BootstrapEntry> {
    vec![
        BootstrapEntry {
            kind: "coordinator".into(),
            addr: "coord.example:7422".into(),
        },
        BootstrapEntry {
            kind: "relay".into(),
            addr: "relay.example:7440".into(),
        },
    ]
}

pub fn meeting_targets(cfg: &Config) -> Vec<BootstrapEntry> {
    if !cfg.network.bootstrap.is_empty() {
        return cfg.network.bootstrap.clone();
    }
    if !cfg.network.coordinator.is_empty() {
        return vec![BootstrapEntry {
            kind: "coordinator".into(),
            addr: format!(
                "{}:{}",
                cfg.network.coordinator, cfg.network.coordinator_port
            ),
        }];
    }
    shipped_bootstrap()
}

pub fn relay_route_for(cfg: &Config) -> String {
    if cfg.network.relay_enabled && !cfg.network.relay_addr.is_empty() {
        cfg.network.relay_addr.clone()
    } else {
        String::new()
    }
}

pub fn split_addr(addr: &str) -> Result<(String, u16)> {
    let (host, port) = addr
        .rsplit_once(':')
        .ok_or_else(|| anyhow!("meeting point address needs host:port"))?;
    Ok((host.to_string(), port.parse()?))
}

pub async fn connect_meeting(addr: &str, identity: &Identity) -> Result<Session<TcpStream>> {
    let (host, port) = split_addr(addr)?;
    let stream = tokio::time::timeout(CONNECT_TIMEOUT, TcpStream::connect((host.as_str(), port)))
        .await
        .map_err(|_| anyhow!("meeting point {addr} timed out"))??;
    stream.set_nodelay(true)?;
    Session::connect(stream, identity).await
}

/// Connect outbound to one bootstrap entry. Tries the list in order and uses the first that answers.
pub async fn connect_one_bootstrap(
    cfg: &Config,
    identity: &Identity,
) -> Result<(BootstrapEntry, Session<TcpStream>)> {
    let mut last = anyhow!("no bootstrap entry");
    for entry in meeting_targets(cfg) {
        match connect_meeting(&entry.addr, identity).await {
            Ok(session) => return Ok((entry, session)),
            Err(e) => last = e,
        }
    }
    Err(last)
}

pub async fn send_announce(session: &mut Session<TcpStream>, ann: &Announcement) -> Result<AnnounceList> {
    verify_announcement(ann)?;
    session
        .send_frame(&Frame::new(FrameType::Announce, json_payload(ann)))
        .await?;
    let frame = session.recv_frame().await?;
    if frame.frame_type != FrameType::AnnounceList {
        bail!("meeting point did not answer announce");
    }
    Ok(json_decode(&frame.payload)?)
}

pub async fn pull_unseen(
    session: &mut Session<TcpStream>,
    seen: &[String],
) -> Result<Vec<Announcement>> {
    let pull = AnnouncePull {
        seen: seen.to_vec(),
    };
    session
        .send_frame(&Frame::new(FrameType::AnnouncePull, json_payload(&pull)))
        .await?;
    let frame = session.recv_frame().await?;
    if frame.frame_type != FrameType::AnnounceList {
        bail!("meeting point did not answer announce pull");
    }
    let list: AnnounceList = json_decode(&frame.payload)?;
    let mut out = Vec::new();
    for ann in list.announcements {
        if verify_announcement(&ann).is_ok() {
            out.push(ann);
        }
    }
    Ok(out)
}

pub async fn announce_and_pull(
    cfg: &Config,
    identity: &Identity,
    ann: &Announcement,
    seen: &[String],
) -> Result<Vec<Announcement>> {
    let (_entry, mut session) = connect_one_bootstrap(cfg, identity).await?;
    let _ = send_announce(&mut session, ann).await?;
    pull_unseen(&mut session, seen).await
}

pub async fn pull_from_bootstrap(
    cfg: &Config,
    identity: &Identity,
    seen: &[String],
) -> Result<Vec<Announcement>> {
    let (_entry, mut session) = connect_one_bootstrap(cfg, identity).await?;
    pull_unseen(&mut session, seen).await
}

/// Handle discovery frames on an accepted Noise session. Used by coordinators and relays.
pub async fn serve_session(
    mut session: Session<TcpStream>,
    live: Arc<Mutex<LiveSet>>,
) -> Result<()> {
    loop {
        let frame = match session.recv_frame().await {
            Ok(f) => f,
            Err(_) => break,
        };
        if check_frame(&frame).is_err() {
            warn!("discovery rejected frame {:?}", frame.frame_type);
            continue;
        }
        if let Some(reply) = handle_frame(&frame, &live).await? {
            session.send_frame(&reply).await?;
        }
    }
    Ok(())
}

pub async fn handle_frame(frame: &Frame, live: &Arc<Mutex<LiveSet>>) -> Result<Option<Frame>> {
    match frame.frame_type {
        FrameType::Announce => {
            let ann: Announcement = json_decode(&frame.payload)?;
            let mut set = live.lock().await;
            match set.accept(ann) {
                Ok(()) => {
                    let list = AnnounceList {
                        announcements: set.live(),
                    };
                    Ok(Some(Frame::new(FrameType::AnnounceList, json_payload(&list))))
                }
                Err(e) => {
                    warn!("announcement rejected: {e:#}");
                    let list = AnnounceList {
                        announcements: vec![],
                    };
                    Ok(Some(Frame::new(FrameType::AnnounceList, json_payload(&list))))
                }
            }
        }
        FrameType::AnnouncePull => {
            let pull: AnnouncePull = if frame.payload.is_empty() {
                AnnouncePull::default()
            } else {
                json_decode(&frame.payload).unwrap_or_default()
            };
            let announcements = live.lock().await.unseen(&pull.seen);
            let list = AnnounceList { announcements };
            Ok(Some(Frame::new(FrameType::AnnounceList, json_payload(&list))))
        }
        _ => Ok(None),
    }
}

pub async fn exchange_once(
    identity: &Identity,
    live: &Arc<Mutex<LiveSet>>,
    peer: &str,
) -> Result<()> {
    let mut session = connect_meeting(peer, identity).await?;
    let seen: Vec<String> = live
        .lock()
        .await
        .live()
        .iter()
        .map(announcement_id)
        .collect();
    let pulled = pull_unseen(&mut session, &seen).await?;
    for ann in pulled {
        if let Ok(checked) = forward_checked(&ann) {
            let _ = live.lock().await.accept(checked);
        }
    }
    let local = live.lock().await.live();
    for ann in local {
        if let Ok(checked) = forward_checked(&ann) {
            let _ = send_announce(&mut session, &checked).await;
        }
    }
    Ok(())
}

pub async fn exchange_loop(
    identity: Identity,
    live: Arc<Mutex<LiveSet>>,
    peers: Vec<String>,
    interval_secs: u64,
) {
    if peers.is_empty() {
        return;
    }
    let wait = interval_secs.max(1);
    loop {
        for peer in &peers {
            if let Err(e) = exchange_once(&identity, &live, peer).await {
                warn!("meeting-point exchange with {peer}: {e:#}");
            }
        }
        tokio::time::sleep(Duration::from_secs(wait)).await;
    }
}

pub async fn accept_discovery(
    stream: TcpStream,
    identity: Identity,
    live: Arc<Mutex<LiveSet>>,
) -> Result<()> {
    let session = Session::accept(stream, &identity).await?;
    serve_session(session, live).await
}

pub fn share_pair(identity: &Identity, relay_route: &str) -> String {
    format!("{} {}", identity.public_hex(), relay_route)
}

pub async fn retry_bootstrap_forever(cfg: Config, identity: Identity) {
    loop {
        match connect_one_bootstrap(&cfg, &identity).await {
            Ok((entry, _)) => {
                info!("bootstrap reached {}", entry.addr);
                return;
            }
            Err(e) => {
                warn!("bootstrap unreachable, local jobs continue: {e:#}");
                tokio::time::sleep(Duration::from_secs(HEARTBEAT_SECS)).await;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::identity::Identity;

    fn sample(identity: &Identity) -> Announcement {
        sign_announcement(
            identity,
            Announcement {
                ed25519_public: identity.public_hex(),
                relay_route: "relay.example:7440".into(),
                stored_models: vec![],
                reserved_vram_mb: 0,
                reserved_ram_mb: 1024,
                used_reserved_vram_mb: 0,
                free_reserved_vram_mb: 0,
                sequence: 1,
                timestamp_ms: 1,
                signature_hex: String::new(),
            },
        )
    }

    #[test]
    fn signed_announcement_verifies_and_bad_signature_does_not_forward() {
        let id = Identity::generate();
        let good = sample(&id);
        assert!(verify_announcement(&good).is_ok());
        assert!(forward_checked(&good).is_ok());
        let mut bad = good.clone();
        bad.signature_hex.replace_range(0..2, "00");
        if bad.signature_hex == good.signature_hex {
            bad.signature_hex.replace_range(0..2, "ff");
        }
        assert!(verify_announcement(&bad).is_err());
        assert!(forward_checked(&bad).is_err());
        let mut live = LiveSet::default();
        assert!(live.accept(bad).is_err());
        assert_eq!(live.len(), 0);
    }

    #[test]
    fn announcement_json_has_no_home_ip_fields() {
        let id = Identity::generate();
        let ann = sample(&id);
        let json = serde_json::to_string(&ann).unwrap();
        assert!(!json.contains("listen_host"));
        assert!(!json.contains("hostname"));
        assert!(!json.contains("data_port"));
        let desc = descriptor_from_announcement(&ann);
        assert!(desc.listen_host.is_empty());
        assert!(desc.hostname.is_empty());
        assert_eq!(desc.relay_route, "relay.example:7440");
    }
}
