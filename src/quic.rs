//! Direct path for trusted peers: QUIC over UDP, TLS 1.3, with packet retransmission.
//! Both sides send outward. The Ed25519 identity is signed over the TLS exporter.
//! Noise stays on the TCP relay. `noise_inside_quic` remains a TBD placeholder and is false.

use crate::frame::{frame_len_from_header, Frame};
use crate::identity::{verify_sig, Identity};
use crate::HEADER_LEN;
use anyhow::{bail, Context, Result};
use quinn::crypto::rustls::{QuicClientConfig, QuicServerConfig};
use quinn::{ClientConfig, Endpoint, ServerConfig};
use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer, ServerName, UnixTime};
use rustls::{DigitallySignedStruct, SignatureScheme};
use std::net::{SocketAddr, ToSocketAddrs, UdpSocket};
use std::sync::{Arc, OnceLock};
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

const ALPN: &[u8] = b"tai1";
const PUNCH: &[u8] = b"TAI1PUNCH";
const ID_MAGIC: &[u8; 8] = b"TAI1QUIC";
const EXPORTER_LABEL: &[u8] = b"EXPORTER-TorrentAI-Ed25519";

static PROVIDER: OnceLock<()> = OnceLock::new();

fn install_provider() {
    PROVIDER.get_or_init(|| {
        let _ = rustls::crypto::ring::default_provider().install_default();
        // ring is the TLS provider used for the Windows and Linux release builds.
    });
}

pub struct QuicSession {
    _endpoint: Endpoint,
    conn: quinn::Connection,
    send: quinn::SendStream,
    recv: quinn::RecvStream,
    pub peer_ed25519: [u8; 32],
}

impl QuicSession {
    pub async fn send_frame(&mut self, frame: &Frame) -> Result<()> {
        let bytes = frame.encode()?;
        self.send.write_u32(bytes.len() as u32).await?;
        self.send.write_all(&bytes).await?;
        self.send.flush().await?;
        Ok(())
    }

    pub async fn recv_frame(&mut self) -> Result<Frame> {
        let n = self.recv.read_u32().await? as usize;
        if n < HEADER_LEN || n > crate::MAX_PAYLOAD as usize + crate::FRAME_OVERHEAD {
            bail!("QUIC frame length {n} is outside the allowed range");
        }
        let mut buf = vec![0u8; n];
        self.recv.read_exact(&mut buf).await?;
        let need = frame_len_from_header(&buf)?;
        if buf.len() < need {
            bail!("truncated QUIC frame");
        }
        Ok(Frame::decode(&buf[..need])?)
    }
}

/// Listen for trusted direct connections. The UDP port is local; no router port is opened.
pub async fn serve_endpoint(bind: &str, port: u16, punch_peers: &[(String, u16)]) -> Result<Endpoint> {
    install_provider();
    let addr = resolve(bind, port)?;
    let socket = UdpSocket::bind(addr).with_context(|| format!("bind QUIC {addr}"))?;
    socket.set_nonblocking(true)?;
    punch_from(&socket, punch_peers);
    let endpoint = Endpoint::new(
        quinn::EndpointConfig::default(),
        Some(server_config()?),
        socket,
        Arc::new(quinn::TokioRuntime),
    )?;
    Ok(endpoint)
}

pub async fn accept(endpoint: &Endpoint, identity: &Identity) -> Result<QuicSession> {
    let incoming = endpoint
        .accept()
        .await
        .context("QUIC endpoint closed")?;
    let conn = incoming.await.context("QUIC handshake failed")?;
    let (send, recv) = conn.accept_bi().await.context("QUIC stream")?;
    finish(endpoint.clone(), conn, send, recv, identity, false).await
}

/// Open a direct QUIC session. The caller sends outward from its own UDP socket.
pub async fn connect(host: &str, port: u16, identity: &Identity) -> Result<QuicSession> {
    install_provider();
    let peer = resolve(host, port)?;
    let bind: SocketAddr = if peer.is_ipv6() {
        "[::]:0".parse().unwrap()
    } else {
        "0.0.0.0:0".parse().unwrap()
    };
    let socket = UdpSocket::bind(bind)?;
    socket.set_nonblocking(true)?;
    // Simultaneous outward send: the dialer transmits before the handshake finishes.
    for _ in 0..3 {
        let _ = socket.send_to(PUNCH, peer);
    }
    let mut endpoint = Endpoint::new(
        quinn::EndpointConfig::default(),
        None,
        socket,
        Arc::new(quinn::TokioRuntime),
    )?;
    endpoint.set_default_client_config(client_config()?);
    let conn = tokio::time::timeout(Duration::from_secs(3), endpoint.connect(peer, "torrentai")?)
        .await
        .context("QUIC connect timed out")?
        .context("QUIC connect failed")?;
    let (send, recv) = conn.open_bi().await.context("QUIC open stream")?;
    finish(endpoint, conn, send, recv, identity, true).await
}

async fn finish(
    endpoint: Endpoint,
    conn: quinn::Connection,
    mut send: quinn::SendStream,
    mut recv: quinn::RecvStream,
    identity: &Identity,
    initiator: bool,
) -> Result<QuicSession> {
    let mut exporter = [0u8; 32];
    conn.export_keying_material(&mut exporter, EXPORTER_LABEL, b"tai1")
        .map_err(|e| anyhow::anyhow!("QUIC exporter: {e:?}"))?;
    let proof = identity_proof(identity, &exporter);
    if initiator {
        send.write_all(&proof).await?;
        send.flush().await?;
        let peer = read_proof(&mut recv, &exporter).await?;
        Ok(QuicSession {
            _endpoint: endpoint,
            conn,
            send,
            recv,
            peer_ed25519: peer,
        })
    } else {
        let peer = read_proof(&mut recv, &exporter).await?;
        send.write_all(&proof).await?;
        send.flush().await?;
        Ok(QuicSession {
            _endpoint: endpoint,
            conn,
            send,
            recv,
            peer_ed25519: peer,
        })
    }
}

fn identity_proof(identity: &Identity, exporter: &[u8; 32]) -> Vec<u8> {
    let mut msg = Vec::from(EXPORTER_LABEL);
    msg.extend_from_slice(exporter);
    let sig = identity.sign(&msg);
    let mut out = Vec::with_capacity(8 + 32 + 64);
    out.extend_from_slice(ID_MAGIC);
    out.extend_from_slice(&identity.public_bytes());
    out.extend_from_slice(&sig);
    out
}

async fn read_proof(recv: &mut quinn::RecvStream, exporter: &[u8; 32]) -> Result<[u8; 32]> {
    let mut buf = [0u8; 8 + 32 + 64];
    recv.read_exact(&mut buf).await?;
    if &buf[..8] != ID_MAGIC {
        bail!("QUIC identity magic mismatch");
    }
    let mut pk = [0u8; 32];
    pk.copy_from_slice(&buf[8..40]);
    let mut sig = [0u8; 64];
    sig.copy_from_slice(&buf[40..104]);
    let mut msg = Vec::from(EXPORTER_LABEL);
    msg.extend_from_slice(exporter);
    if !verify_sig(&pk, &msg, &sig) {
        bail!("QUIC peer Ed25519 signature does not match this TLS session");
    }
    Ok(pk)
}

fn punch_from(socket: &UdpSocket, peers: &[(String, u16)]) {
    for (host, port) in peers {
        if let Ok(addr) = resolve(host, *port) {
            for _ in 0..3 {
                let _ = socket.send_to(PUNCH, addr);
            }
        }
    }
}

fn resolve(host: &str, port: u16) -> Result<SocketAddr> {
    (host, port)
        .to_socket_addrs()?
        .next()
        .with_context(|| format!("resolve {host}:{port}"))
}

fn server_config() -> Result<ServerConfig> {
    let (cert, key) = self_signed()?;
    let mut crypto = rustls::ServerConfig::builder()
        .with_no_client_auth()
        .with_single_cert(vec![cert], key)?;
    crypto.alpn_protocols = vec![ALPN.to_vec()];
    let quic = QuicServerConfig::try_from(crypto)?;
    Ok(ServerConfig::with_crypto(Arc::new(quic)))
}

fn client_config() -> Result<ClientConfig> {
    let mut crypto = rustls::ClientConfig::builder()
        .dangerous()
        .with_custom_certificate_verifier(Arc::new(AcceptAnyCert))
        .with_no_client_auth();
    crypto.alpn_protocols = vec![ALPN.to_vec()];
    let quic = QuicClientConfig::try_from(crypto)?;
    Ok(ClientConfig::new(Arc::new(quic)))
}

fn self_signed() -> Result<(CertificateDer<'static>, PrivateKeyDer<'static>)> {
    let cert = rcgen::generate_simple_self_signed(vec!["torrentai".into()])?;
    let cert_der = CertificateDer::from(cert.cert.der().to_vec());
    let key = PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(cert.key_pair.serialize_der()));
    Ok((cert_der, key))
}

#[derive(Debug)]
struct AcceptAnyCert;

impl ServerCertVerifier for AcceptAnyCert {
    fn verify_server_cert(
        &self,
        _end_entity: &CertificateDer<'_>,
        _intermediates: &[CertificateDer<'_>],
        _server_name: &ServerName<'_>,
        _ocsp_response: &[u8],
        _now: UnixTime,
    ) -> Result<ServerCertVerified, rustls::Error> {
        // The certificate only starts TLS 1.3. The peer is accepted only after the Ed25519 proof.
        Ok(ServerCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        _message: &[u8],
        _cert: &CertificateDer<'_>,
        _dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        Ok(HandshakeSignatureValid::assertion())
    }

    fn verify_tls13_signature(
        &self,
        _message: &[u8],
        _cert: &CertificateDer<'_>,
        _dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        Ok(HandshakeSignatureValid::assertion())
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        rustls::crypto::ring::default_provider()
            .signature_verification_algorithms
            .supported_schemes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::FrameType;

    #[tokio::test]
    async fn quic_binds_verified_ed25519_identity() {
        let server_id = Identity::generate();
        let client_id = Identity::generate();
        let endpoint = serve_endpoint("127.0.0.1", 19641, &[]).await.unwrap();
        let server_id_c = server_id.clone();
        let client_pub = client_id.public_bytes();
        let endpoint_c = endpoint.clone();
        let (done_tx, done_rx) = tokio::sync::oneshot::channel::<()>();
        let server = tokio::spawn(async move {
            let mut session = accept(&endpoint_c, &server_id_c).await.expect("accept");
            let frame = session.recv_frame().await.expect("server recv");
            assert_eq!(frame.frame_type, FrameType::Heartbeat);
            assert_eq!(session.peer_ed25519, client_pub);
            session
                .send_frame(&Frame::new(FrameType::Heartbeat, b"pong".to_vec()))
                .await
                .expect("server send");
            let _ = done_rx.await;
        });
        let mut client = connect("127.0.0.1", 19641, &client_id).await.expect("connect");
        assert_eq!(client.peer_ed25519, server_id.public_bytes());
        client
            .send_frame(&Frame::new(FrameType::Heartbeat, b"ping".to_vec()))
            .await
            .expect("client send");
        let reply = client.recv_frame().await.expect("client recv");
        assert_eq!(reply.payload, b"pong");
        let _ = done_tx.send(());
        server.await.unwrap();
    }
}
