//! Peer sessions. Trusted direct peers use QUIC. Everyone else uses the relay over TCP.
//! If the QUIC path cannot be opened, a trusted peer falls back to the relay.

use crate::config::Config;
use crate::frame::Frame;
use crate::identity::Identity;
use crate::noise::Session;
use crate::quic::{self, QuicSession};
use crate::relay::{RelayClient, RelayStream};
use anyhow::{bail, Result};
use std::sync::Arc;
use tokio::net::TcpStream;

pub enum PeerLink {
    Quic(QuicSession),
    NoiseRelay(Session<RelayStream>),
}

impl PeerLink {
    pub fn peer_ed25519(&self) -> [u8; 32] {
        match self {
            Self::Quic(s) => s.peer_ed25519,
            Self::NoiseRelay(s) => s.peer_ed25519,
        }
    }

    pub fn path_name(&self) -> &'static str {
        match self {
            Self::Quic(_) => "quic",
            Self::NoiseRelay(_) => "relay",
        }
    }

    pub async fn send_frame(&mut self, frame: &Frame) -> Result<()> {
        match self {
            Self::Quic(s) => s.send_frame(frame).await,
            Self::NoiseRelay(s) => s.send_frame(frame).await,
        }
    }

    pub async fn recv_frame(&mut self) -> Result<Frame> {
        match self {
            Self::Quic(s) => s.recv_frame().await,
            Self::NoiseRelay(s) => s.recv_frame().await,
        }
    }
}

/// Connect to a peer. A direct QUIC path requires the peer key to be explicitly trusted.
pub async fn connect_peer(
    cfg: &Config,
    identity: &Identity,
    host: &str,
    port: u16,
    peer_key: Option<[u8; 32]>,
    relay: &mut Option<Arc<RelayClient>>,
) -> Result<PeerLink> {
    let trusted = peer_key
        .map(|k| cfg.trust.key_trusted(&hex::encode(k)))
        .unwrap_or(false);
    if trusted {
        match quic::connect(host, port, identity).await {
            Ok(session) => {
                if let Some(want) = peer_key {
                    if session.peer_ed25519 != want {
                        bail!("QUIC peer key does not match the advertised Ed25519 identity");
                    }
                }
                if !cfg.trust.key_trusted(&hex::encode(session.peer_ed25519)) {
                    bail!("QUIC peer is not in trust.trusted_keys");
                }
                return Ok(PeerLink::Quic(session));
            }
            Err(quic_err) => {
                if cfg.network.relay_enabled && !cfg.network.relay_addr.is_empty() {
                    let link = relay_link(cfg, identity, peer_key, relay).await?;
                    if let Some(want) = peer_key {
                        if link.peer_ed25519() != want {
                            bail!("relay peer key does not match the advertised Ed25519 identity");
                        }
                    }
                    let _ = quic_err;
                    return Ok(link);
                }
                bail!("direct QUIC path failed and no relay is configured: {quic_err:#}");
            }
        }
    }
    if cfg.network.relay_enabled && !cfg.network.relay_addr.is_empty() {
        let link = relay_link(cfg, identity, peer_key, relay).await?;
        if let Some(want) = peer_key {
            if link.peer_ed25519() != want {
                bail!("relay peer key does not match the advertised Ed25519 identity");
            }
        }
        return Ok(link);
    }
    bail!("untrusted peer requires the blind relay; a direct path requires an explicit trusted key");
}

async fn relay_link(
    cfg: &Config,
    identity: &Identity,
    peer_key: Option<[u8; 32]>,
    relay: &mut Option<Arc<RelayClient>>,
) -> Result<PeerLink> {
    let Some(want) = peer_key else {
        bail!("relay dial needs the peer Ed25519 key");
    };
    if relay.is_none() {
        let client = RelayClient::connect(&cfg.network.relay_addr, identity.public_bytes()).await?;
        *relay = Some(client);
    }
    let stream = relay.as_ref().unwrap().dial(want).await?;
    let session = Session::connect_io(stream, identity).await?;
    Ok(PeerLink::NoiseRelay(session))
}

/// Direct TCP is not the trusted path. Kept only so a caller cannot open it by accident.
#[allow(dead_code)]
fn _tcp_is_not_the_direct_path(_: TcpStream) {}
