//! Noise_XX, with the Ed25519 identity bound to the Noise static key.
//! Direct connections use TCP. The blind relay carries the same Noise session.

use crate::frame::{frame_len_from_header, Frame};
use crate::identity::{verify_sig, Identity};
use crate::HEADER_LEN;
use anyhow::{anyhow, bail, Context, Result};
use snow::{Builder, TransportState};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};
use tokio::net::TcpStream;

const NOISE_PARAMS: &str = "Noise_XX_25519_ChaChaPoly_BLAKE2s";
const MAX_NOISE: usize = 65535;

pub trait NoiseIo: AsyncRead + AsyncWrite + Unpin + Send {}
impl<T: AsyncRead + AsyncWrite + Unpin + Send> NoiseIo for T {}

pub struct Session<S: NoiseIo = TcpStream> {
    stream: S,
    transport: TransportState,
    pub peer_ed25519: [u8; 32],
}

impl Session<TcpStream> {
    pub async fn connect(stream: TcpStream, identity: &Identity) -> Result<Self> {
        set_nodelay(&stream)?;
        Self::connect_io(stream, identity).await
    }

    pub async fn accept(stream: TcpStream, identity: &Identity) -> Result<Self> {
        set_nodelay(&stream)?;
        Self::accept_io(stream, identity).await
    }
}

impl<S: NoiseIo> Session<S> {
    pub async fn connect_io(mut stream: S, identity: &Identity) -> Result<Self> {
        let builder = Builder::new(NOISE_PARAMS.parse()?);
        let static_key = builder.generate_keypair()?;
        let mut hs = builder
            .local_private_key(&static_key.private)
            .build_initiator()?;

        let mut buf = vec![0u8; MAX_NOISE];
        let n = hs.write_message(&[], &mut buf)?;
        write_blob(&mut stream, &buf[..n]).await?;

        let msg = read_blob(&mut stream).await?;
        let mut payload = vec![0u8; MAX_NOISE];
        let n = hs.read_message(&msg, &mut payload)?;
        let peer_ed = parse_identity_payload(&payload[..n], hs.get_remote_static())?;

        let bind = bind_payload(identity, &static_key.public);
        let n = hs.write_message(&bind, &mut buf)?;
        write_blob(&mut stream, &buf[..n]).await?;

        let transport = hs.into_transport_mode()?;
        Ok(Self {
            stream,
            transport,
            peer_ed25519: peer_ed,
        })
    }

    pub async fn accept_io(mut stream: S, identity: &Identity) -> Result<Self> {
        let builder = Builder::new(NOISE_PARAMS.parse()?);
        let static_key = builder.generate_keypair()?;
        let mut hs = builder
            .local_private_key(&static_key.private)
            .build_responder()?;

        let msg = read_blob(&mut stream).await?;
        let mut payload = vec![0u8; MAX_NOISE];
        hs.read_message(&msg, &mut payload)?;

        let bind = bind_payload(identity, &static_key.public);
        let mut buf = vec![0u8; MAX_NOISE];
        let n = hs.write_message(&bind, &mut buf)?;
        write_blob(&mut stream, &buf[..n]).await?;

        let msg = read_blob(&mut stream).await?;
        let n = hs.read_message(&msg, &mut payload)?;
        let peer_ed = parse_identity_payload(&payload[..n], hs.get_remote_static())?;

        let transport = hs.into_transport_mode()?;
        Ok(Self {
            stream,
            transport,
            peer_ed25519: peer_ed,
        })
    }

    pub async fn send_frame(&mut self, frame: &Frame) -> Result<()> {
        let plain = frame.encode()?;
        if plain.len() + 16 > MAX_NOISE {
            self.send_large(&plain).await
        } else {
            let mut buf = vec![0u8; MAX_NOISE];
            let n = self.transport.write_message(&plain, &mut buf)?;
            write_blob(&mut self.stream, &buf[..n]).await
        }
    }

    async fn send_large(&mut self, plain: &[u8]) -> Result<()> {
        let mut hdr = Vec::from(*b"BIG1");
        hdr.extend_from_slice(&(plain.len() as u32).to_be_bytes());
        let mut buf = vec![0u8; MAX_NOISE];
        let n = self.transport.write_message(&hdr, &mut buf)?;
        write_blob(&mut self.stream, &buf[..n]).await?;
        for chunk in plain.chunks(60_000) {
            let n = self.transport.write_message(chunk, &mut buf)?;
            write_blob(&mut self.stream, &buf[..n]).await?;
        }
        Ok(())
    }

    pub async fn recv_frame(&mut self) -> Result<Frame> {
        let first = self.recv_msg().await?;
        let plain = if first.starts_with(b"BIG1") && first.len() == 8 {
            let len = u32::from_be_bytes(first[4..8].try_into().unwrap()) as usize;
            let mut acc = Vec::with_capacity(len);
            while acc.len() < len {
                acc.extend_from_slice(&self.recv_msg().await?);
            }
            acc.truncate(len);
            acc
        } else {
            first
        };
        if plain.len() < HEADER_LEN {
            bail!("short frame");
        }
        let need = frame_len_from_header(&plain)?;
        if plain.len() < need {
            bail!("truncated decrypted frame");
        }
        Ok(Frame::decode(&plain[..need])?)
    }

    async fn recv_msg(&mut self) -> Result<Vec<u8>> {
        let blob = read_blob(&mut self.stream).await?;
        let mut out = vec![0u8; MAX_NOISE];
        let n = self.transport.read_message(&blob, &mut out)?;
        out.truncate(n);
        Ok(out)
    }
}

fn bind_payload(identity: &Identity, noise_static: &[u8]) -> Vec<u8> {
    let sig = identity.sign(noise_static);
    let mut out = Vec::with_capacity(32 + 64);
    out.extend_from_slice(&identity.public_bytes());
    out.extend_from_slice(&sig);
    out
}

fn parse_identity_payload(payload: &[u8], remote_static: Option<&[u8]>) -> Result<[u8; 32]> {
    if payload.len() < 96 {
        bail!("identity payload too short");
    }
    let mut pk = [0u8; 32];
    pk.copy_from_slice(&payload[..32]);
    let mut sig = [0u8; 64];
    sig.copy_from_slice(&payload[32..96]);
    let remote = remote_static.ok_or_else(|| anyhow!("missing remote noise static"))?;
    if !verify_sig(&pk, remote, &sig) {
        bail!("ed25519 identity is not bound to the noise static key");
    }
    Ok(pk)
}

fn set_nodelay(stream: &TcpStream) -> Result<()> {
    stream.set_nodelay(true).context("TCP_NODELAY")?;
    Ok(())
}

async fn write_blob<S: AsyncWrite + Unpin>(stream: &mut S, data: &[u8]) -> Result<()> {
    stream.write_u16(data.len() as u16).await?;
    stream.write_all(data).await?;
    stream.flush().await?;
    Ok(())
}

async fn read_blob<S: AsyncRead + Unpin>(stream: &mut S) -> Result<Vec<u8>> {
    let n = stream.read_u16().await? as usize;
    let mut buf = vec![0u8; n];
    stream.read_exact(&mut buf).await?;
    Ok(buf)
}

pub fn relay_status() -> &'static str {
    "blind relay forwards opaque Noise frames by destination Ed25519 key and does not terminate the session"
}
