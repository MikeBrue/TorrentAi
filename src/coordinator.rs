//! Coordinator / registry: discovery and registration only. No tensor data, no debt ledger.

use crate::allowlist::check_frame;
use crate::discovery::{self, LiveSet};
use crate::frame::{Frame, FrameType};
use crate::identity::Identity;
use crate::messages::{json_decode, json_payload, CapabilityDescriptor};
use crate::noise::Session;
use anyhow::Result;
use std::collections::HashMap;
use std::sync::Arc;
use tokio::net::TcpListener;
use tokio::sync::Mutex;
use tracing::{info, warn};

pub struct Registry {
    pub nodes: HashMap<String, CapabilityDescriptor>,
    pub live: Arc<Mutex<LiveSet>>,
}

impl Default for Registry {
    fn default() -> Self {
        Self {
            nodes: HashMap::new(),
            live: Arc::new(Mutex::new(LiveSet::default())),
        }
    }
}

impl Registry {
    pub fn with_live_timeout_ms(timeout_ms: u64) -> Self {
        Self {
            nodes: HashMap::new(),
            live: Arc::new(Mutex::new(LiveSet::with_timeout_ms(timeout_ms))),
        }
    }
}

pub async fn serve(bind: String, port: u16, identity: Identity, registry: Arc<Mutex<Registry>>) -> Result<()> {
    let listener = TcpListener::bind((bind.as_str(), port)).await?;
    info!("coordinator on {port}");
    loop {
        let (stream, addr) = listener.accept().await?;
        let identity = identity.clone();
        let registry = registry.clone();
        tokio::spawn(async move {
            if let Err(e) = handle(stream, identity, registry).await {
                warn!("coordinator {addr}: {e:#}");
            }
        });
    }
}

async fn handle(stream: tokio::net::TcpStream, identity: Identity, registry: Arc<Mutex<Registry>>) -> Result<()> {
    let mut session = Session::accept(stream, &identity).await?;
    loop {
        let frame = match session.recv_frame().await {
            Ok(f) => f,
            Err(_) => break,
        };
        if check_frame(&frame).is_err() {
            warn!("coordinator rejected frame {:?}", frame.frame_type);
            continue;
        }
        match frame.frame_type {
            FrameType::HelloRegister | FrameType::Heartbeat => {
                let cap: CapabilityDescriptor = json_decode(&frame.payload)?;
                registry.lock().await.nodes.insert(cap.node_id.clone(), cap);
                let ack = Frame::new(FrameType::Heartbeat, b"registered".to_vec());
                session.send_frame(&ack).await?;
            }
            FrameType::CacheDigest => {
                // lookup: payload is model id hex or empty for all
                let want = String::from_utf8_lossy(&frame.payload).to_string();
                let nodes = registry.lock().await;
                let list: Vec<&CapabilityDescriptor> = nodes
                    .nodes
                    .values()
                    .filter(|n| {
                        want.is_empty()
                            || n.stored_models
                                .iter()
                                .any(|m| m.model_id_hex == want || m.name == want)
                    })
                    .collect();
                let payload = json_payload(&list);
                session
                    .send_frame(&Frame::new(FrameType::CacheDigest, payload))
                    .await?;
            }
            FrameType::Announce | FrameType::AnnouncePull => {
                let live = registry.lock().await.live.clone();
                if let Some(reply) = discovery::handle_frame(&frame, &live).await? {
                    session.send_frame(&reply).await?;
                }
            }
            _ => {
                warn!("coordinator does not accept {:?}", frame.frame_type);
            }
        }
    }
    Ok(())
}

pub async fn register(
    host: &str,
    port: u16,
    identity: &Identity,
    cap: &CapabilityDescriptor,
) -> Result<()> {
    let stream = tokio::net::TcpStream::connect((host, port)).await?;
    let mut session = Session::connect(stream, identity).await?;
    session
        .send_frame(&Frame::new(FrameType::HelloRegister, json_payload(cap)))
        .await?;
    let _ = session.recv_frame().await?;
    Ok(())
}

pub async fn lookup(
    host: &str,
    port: u16,
    identity: &Identity,
    model: &str,
) -> Result<Vec<CapabilityDescriptor>> {
    let stream = tokio::net::TcpStream::connect((host, port)).await?;
    let mut session = Session::connect(stream, identity).await?;
    session
        .send_frame(&Frame::new(FrameType::CacheDigest, model.as_bytes().to_vec()))
        .await?;
    let frame = session.recv_frame().await?;
    let list: Vec<CapabilityDescriptor> = json_decode(&frame.payload)?;
    Ok(list)
}
