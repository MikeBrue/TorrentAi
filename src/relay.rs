//! Single outbound-only blind relay.
//! Nodes register by Ed25519 public key. The relay forwards bytes and cannot read Noise payloads.
//! A separate Noise connection on the same port carries signed discovery announcements only.

use crate::discovery::{self, LiveSet};
use crate::identity::Identity;
use anyhow::{bail, Result};
use std::collections::HashMap;
use std::sync::Arc;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{mpsc, Mutex};
use tracing::{info, warn};

const MAX_FRAME: usize = 2 * 1024 * 1024;

const REGISTER: u8 = 1;
const CONNECT: u8 = 2;
const INCOMING: u8 = 3;
const DATA: u8 = 4;
const CLOSE: u8 = 5;
const OK: u8 = 6;
const ERR: u8 = 7;

type LinkTx = mpsc::Sender<Vec<u8>>;

#[derive(Default)]
struct RelayState {
    nodes: HashMap<[u8; 32], LinkTx>,
    sessions: HashMap<u32, ([u8; 32], [u8; 32])>,
}

pub async fn serve(bind: String, port: u16) -> Result<()> {
    serve_meeting(bind, port, Identity::generate(), vec![], 30).await
}

/// Relay plus discovery live set. `exchange_peers` are other meeting points as host:port.
pub async fn serve_meeting(
    bind: String,
    port: u16,
    identity: Identity,
    exchange_peers: Vec<String>,
    exchange_secs: u64,
) -> Result<()> {
    serve_meeting_with_live(
        bind,
        port,
        identity,
        Arc::new(Mutex::new(LiveSet::default())),
        exchange_peers,
        exchange_secs,
    )
    .await
}

pub async fn serve_meeting_with_live(
    bind: String,
    port: u16,
    identity: Identity,
    live: Arc<Mutex<LiveSet>>,
    exchange_peers: Vec<String>,
    exchange_secs: u64,
) -> Result<()> {
    let listener = TcpListener::bind((bind.as_str(), port)).await?;
    info!("blind relay on {bind}:{port}");
    let state = Arc::new(Mutex::new(RelayState::default()));
    if !exchange_peers.is_empty() {
        let id = identity.clone();
        let live_ex = live.clone();
        tokio::spawn(discovery::exchange_loop(
            id,
            live_ex,
            exchange_peers,
            exchange_secs,
        ));
    }
    loop {
        let (stream, addr) = listener.accept().await?;
        let state = state.clone();
        let identity = identity.clone();
        let live = live.clone();
        tokio::spawn(async move {
            if let Err(e) = handle_accepted(stream, state, identity, live).await {
                warn!("relay client {addr}: {e:#}");
            }
        });
    }
}

async fn handle_accepted(
    stream: TcpStream,
    state: Arc<Mutex<RelayState>>,
    identity: Identity,
    live: Arc<Mutex<LiveSet>>,
) -> Result<()> {
    stream.set_nodelay(true)?;
    let mut peek = [0u8; 4];
    let n = stream.peek(&mut peek).await?;
    // Relay REGISTER is a 33-byte length-prefixed frame. Discovery uses a Noise handshake.
    if n >= 4 && u32::from_be_bytes(peek) == 33 {
        handle_client(stream, state).await
    } else {
        discovery::accept_discovery(stream, identity, live).await
    }
}

async fn handle_client(mut stream: TcpStream, state: Arc<Mutex<RelayState>>) -> Result<()> {
    stream.set_nodelay(true)?;
    let first = read_frame(&mut stream).await?;
    if first.first().copied() != Some(REGISTER) || first.len() != 33 {
        bail!("relay expects REGISTER");
    }
    let mut pk = [0u8; 32];
    pk.copy_from_slice(&first[1..33]);
    let (tx, mut rx) = mpsc::channel::<Vec<u8>>(64);
    {
        let mut st = state.lock().await;
        st.nodes.insert(pk, tx);
    }
    write_frame(&mut stream, &[OK]).await?;

    let (mut reader, mut writer) = stream.into_split();
    let writer_task = tokio::spawn(async move {
        while let Some(frame) = rx.recv().await {
            if write_frame(&mut writer, &frame).await.is_err() {
                break;
            }
        }
    });

    let result = async {
        loop {
            let frame = read_frame(&mut reader).await?;
            if frame.is_empty() {
                continue;
            }
            match frame[0] {
                CONNECT => {
                    if frame.len() != 37 {
                        bail!("short CONNECT");
                    }
                    let mut dest = [0u8; 32];
                    dest.copy_from_slice(&frame[1..33]);
                    let session = u32::from_be_bytes(frame[33..37].try_into().unwrap());
                    let mut st = state.lock().await;
                    let Some(dest_tx) = st.nodes.get(&dest).cloned() else {
                        drop(st);
                        // Tell the caller the destination is not registered.
                        let mut err = vec![ERR];
                        err.extend_from_slice(b"destination not registered");
                        // The writer task owns the socket; send via our own channel if still present.
                        let st = state.lock().await;
                        if let Some(tx) = st.nodes.get(&pk) {
                            let _ = tx.send(err).await;
                        }
                        continue;
                    };
                    st.sessions.insert(session, (pk, dest));
                    let mut incoming = vec![INCOMING];
                    incoming.extend_from_slice(&pk);
                    incoming.extend_from_slice(&session.to_be_bytes());
                    drop(st);
                    let _ = dest_tx.send(incoming).await;
                    let st = state.lock().await;
                    if let Some(tx) = st.nodes.get(&pk) {
                        let _ = tx.send(vec![OK]).await;
                    }
                }
                DATA => {
                    if frame.len() < 5 {
                        continue;
                    }
                    let session = u32::from_be_bytes(frame[1..5].try_into().unwrap());
                    let st = state.lock().await;
                    let Some((a, b)) = st.sessions.get(&session).copied() else {
                        continue;
                    };
                    let other = if pk == a {
                        b
                    } else if pk == b {
                        a
                    } else {
                        continue;
                    };
                    if let Some(tx) = st.nodes.get(&other).cloned() {
                        drop(st);
                        let _ = tx.send(frame).await;
                    }
                }
                CLOSE => {
                    if frame.len() < 5 {
                        continue;
                    }
                    let session = u32::from_be_bytes(frame[1..5].try_into().unwrap());
                    let mut st = state.lock().await;
                    if let Some((a, b)) = st.sessions.remove(&session) {
                        let other = if pk == a { b } else { a };
                        if let Some(tx) = st.nodes.get(&other).cloned() {
                            drop(st);
                            let _ = tx.send(frame).await;
                        }
                    }
                }
                _ => {}
            }
        }
        #[allow(unreachable_code)]
        Ok::<(), anyhow::Error>(())
    }
    .await;

    writer_task.abort();
    let mut st = state.lock().await;
    st.nodes.remove(&pk);
    st.sessions.retain(|_, (a, b)| *a != pk && *b != pk);
    result
}

async fn read_frame<R: AsyncReadExt + Unpin>(r: &mut R) -> Result<Vec<u8>> {
    let n = r.read_u32().await? as usize;
    if n == 0 || n > MAX_FRAME {
        bail!("bad relay frame length {n}");
    }
    let mut buf = vec![0u8; n];
    r.read_exact(&mut buf).await?;
    Ok(buf)
}

async fn write_frame<W: AsyncWriteExt + Unpin>(w: &mut W, payload: &[u8]) -> Result<()> {
    w.write_u32(payload.len() as u32).await?;
    w.write_all(payload).await?;
    w.flush().await?;
    Ok(())
}

/// One outbound relay connection. Dials and accepts Noise sessions through the relay.
pub struct RelayClient {
    tx: mpsc::Sender<Vec<u8>>,
    incoming: Mutex<mpsc::Receiver<RelayStream>>,
    sessions: Arc<Mutex<HashMap<u32, mpsc::Sender<Vec<u8>>>>>,
    next_session: std::sync::atomic::AtomicU32,
}

pub struct RelayStream {
    session: u32,
    tx: mpsc::Sender<Vec<u8>>,
    rx: mpsc::Receiver<Vec<u8>>,
    pending: Vec<u8>,
    pending_off: usize,
}

impl RelayClient {
    pub async fn connect(addr: &str, public: [u8; 32]) -> Result<Arc<Self>> {
        let (host, port) = split_addr(addr)?;
        let mut stream = TcpStream::connect((host.as_str(), port)).await?;
        stream.set_nodelay(true)?;
        let mut reg = vec![REGISTER];
        reg.extend_from_slice(&public);
        write_frame(&mut stream, &reg).await?;
        let ack = read_frame(&mut stream).await?;
        if ack.first().copied() != Some(OK) {
            bail!("relay refused registration");
        }
        let (tx, mut outbound) = mpsc::channel::<Vec<u8>>(64);
        let (in_tx, in_rx) = mpsc::channel::<RelayStream>(16);
        let sessions: Arc<Mutex<HashMap<u32, mpsc::Sender<Vec<u8>>>>> =
            Arc::new(Mutex::new(HashMap::new()));
        let client = Arc::new(Self {
            tx: tx.clone(),
            incoming: Mutex::new(in_rx),
            sessions: sessions.clone(),
            next_session: std::sync::atomic::AtomicU32::new(1),
        });

        let (mut reader, mut writer) = stream.into_split();
        tokio::spawn(async move {
            while let Some(frame) = outbound.recv().await {
                if write_frame(&mut writer, &frame).await.is_err() {
                    break;
                }
            }
        });
        let sessions_r = sessions.clone();
        let tx_r = tx.clone();
        tokio::spawn(async move {
            loop {
                let frame = match read_frame(&mut reader).await {
                    Ok(f) => f,
                    Err(_) => break,
                };
                if frame.is_empty() {
                    continue;
                }
                match frame[0] {
                    INCOMING if frame.len() == 37 => {
                        let session = u32::from_be_bytes(frame[33..37].try_into().unwrap());
                        let (data_tx, data_rx) = mpsc::channel(64);
                        sessions_r.lock().await.insert(session, data_tx);
                        let stream = RelayStream {
                            session,
                            tx: tx_r.clone(),
                            rx: data_rx,
                            pending: Vec::new(),
                            pending_off: 0,
                        };
                        let _ = in_tx.send(stream).await;
                    }
                    DATA if frame.len() >= 5 => {
                        let session = u32::from_be_bytes(frame[1..5].try_into().unwrap());
                        let payload = frame[5..].to_vec();
                        if let Some(tx) = sessions_r.lock().await.get(&session).cloned() {
                            let _ = tx.send(payload).await;
                        }
                    }
                    CLOSE if frame.len() >= 5 => {
                        let session = u32::from_be_bytes(frame[1..5].try_into().unwrap());
                        sessions_r.lock().await.remove(&session);
                    }
                    _ => {}
                }
            }
        });
        Ok(client)
    }

    pub async fn dial(&self, dest: [u8; 32]) -> Result<RelayStream> {
        let session = self
            .next_session
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let (data_tx, data_rx) = mpsc::channel(64);
        self.sessions.lock().await.insert(session, data_tx);
        let mut frame = vec![CONNECT];
        frame.extend_from_slice(&dest);
        frame.extend_from_slice(&session.to_be_bytes());
        self.tx.send(frame).await?;
        // Give the relay a moment to answer. A missing peer surfaces as the later Noise handshake failing.
        tokio::time::sleep(std::time::Duration::from_millis(30)).await;
        Ok(RelayStream {
            session,
            tx: self.tx.clone(),
            rx: data_rx,
            pending: Vec::new(),
            pending_off: 0,
        })
    }

    pub async fn accept(&self) -> Option<RelayStream> {
        self.incoming.lock().await.recv().await
    }
}

impl tokio::io::AsyncRead for RelayStream {
    fn poll_read(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
        buf: &mut tokio::io::ReadBuf<'_>,
    ) -> std::task::Poll<std::io::Result<()>> {
        if self.pending_off < self.pending.len() {
            let n = (self.pending.len() - self.pending_off).min(buf.remaining());
            buf.put_slice(&self.pending[self.pending_off..self.pending_off + n]);
            self.pending_off += n;
            return std::task::Poll::Ready(Ok(()));
        }
        match self.rx.poll_recv(cx) {
            std::task::Poll::Ready(Some(data)) => {
                self.pending = data;
                self.pending_off = 0;
                let n = self.pending.len().min(buf.remaining());
                buf.put_slice(&self.pending[..n]);
                self.pending_off = n;
                std::task::Poll::Ready(Ok(()))
            }
            std::task::Poll::Ready(None) => std::task::Poll::Ready(Ok(())),
            std::task::Poll::Pending => std::task::Poll::Pending,
        }
    }
}

impl tokio::io::AsyncWrite for RelayStream {
    fn poll_write(
        self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
        buf: &[u8],
    ) -> std::task::Poll<std::io::Result<usize>> {
        let mut frame = vec![DATA];
        frame.extend_from_slice(&self.session.to_be_bytes());
        frame.extend_from_slice(buf);
        match self.tx.try_send(frame) {
            Ok(()) => std::task::Poll::Ready(Ok(buf.len())),
            Err(mpsc::error::TrySendError::Full(_)) => {
                cx.waker().wake_by_ref();
                std::task::Poll::Pending
            }
            Err(_) => std::task::Poll::Ready(Err(std::io::Error::new(
                std::io::ErrorKind::BrokenPipe,
                "relay closed",
            ))),
        }
    }

    fn poll_flush(
        self: std::pin::Pin<&mut Self>,
        _cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<std::io::Result<()>> {
        std::task::Poll::Ready(Ok(()))
    }

    fn poll_shutdown(
        self: std::pin::Pin<&mut Self>,
        _cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<std::io::Result<()>> {
        let mut frame = vec![CLOSE];
        frame.extend_from_slice(&self.session.to_be_bytes());
        let _ = self.tx.try_send(frame);
        std::task::Poll::Ready(Ok(()))
    }
}

fn split_addr(addr: &str) -> Result<(String, u16)> {
    let (h, p) = addr
        .rsplit_once(':')
        .ok_or_else(|| anyhow::anyhow!("relay address must be host:port"))?;
    Ok((h.to_string(), p.parse()?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::{Frame, FrameType};
    use crate::identity::Identity;
    use crate::noise::Session;

    #[tokio::test]
    async fn relay_forwards_noise_without_reading_it() {
        let port = 18440;
        tokio::spawn(async move {
            let _ = serve("127.0.0.1".into(), port).await;
        });
        tokio::time::sleep(std::time::Duration::from_millis(80)).await;
        let a = Identity::generate();
        let b = Identity::generate();
        let ca = RelayClient::connect(&format!("127.0.0.1:{port}"), a.public_bytes())
            .await
            .unwrap();
        let cb = RelayClient::connect(&format!("127.0.0.1:{port}"), b.public_bytes())
            .await
            .unwrap();
        let b_pub = b.public_bytes();
        let server = tokio::spawn(async move {
            let stream = cb.accept().await.unwrap();
            let mut session = Session::accept_io(stream, &b).await.unwrap();
            let frame = session.recv_frame().await.unwrap();
            assert_eq!(frame.frame_type, FrameType::Heartbeat);
            session
                .send_frame(&Frame::new(FrameType::Heartbeat, b"pong".to_vec()))
                .await
                .unwrap();
        });
        let stream = ca.dial(b_pub).await.unwrap();
        let mut session = Session::connect_io(stream, &a).await.unwrap();
        session
            .send_frame(&Frame::new(FrameType::Heartbeat, b"ping".to_vec()))
            .await
            .unwrap();
        let reply = session.recv_frame().await.unwrap();
        assert_eq!(reply.payload, b"pong");
        server.await.unwrap();
    }
}
