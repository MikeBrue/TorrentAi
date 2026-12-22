//! NodeMon: resource advertisement, reservations, queue depth, stored-model catalog.
//! Publishes telemetry. It never carries tensor data and never schedules work.

use crate::frame::{Frame, FrameType};
use crate::messages::{
    json_decode, CapabilityDescriptor, ReservationRecord, StoredModelAd, UsageTick,
};
use crate::noise::Session;
use anyhow::Result;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::net::TcpListener;
use tokio::sync::Mutex;
use tracing::{info, warn};

#[derive(Clone, Debug, Default)]
pub struct Bloom {
    bits: Vec<u8>,
}

impl Bloom {
    pub fn new(bytes: usize) -> Self {
        Self {
            bits: vec![0u8; bytes],
        }
    }

    pub fn insert(&mut self, key: &str) {
        for i in 0..3 {
            let bit = hash_bit(key, i, self.bits.len() * 8);
            self.bits[bit / 8] |= 1 << (bit % 8);
        }
    }

    pub fn maybe_contains(&self, key: &str) -> bool {
        for i in 0..3 {
            let bit = hash_bit(key, i, self.bits.len() * 8);
            if self.bits[bit / 8] & (1 << (bit % 8)) == 0 {
                return false;
            }
        }
        true
    }

    pub fn as_bytes(&self) -> &[u8] {
        &self.bits
    }
}

fn hash_bit(key: &str, salt: u32, nbits: usize) -> usize {
    let mut h = blake3::Hasher::new();
    h.update(&salt.to_le_bytes());
    h.update(key.as_bytes());
    let out = h.finalize();
    let v = u32::from_le_bytes(out.as_bytes()[0..4].try_into().unwrap()) as usize;
    v % nbits.max(1)
}

#[derive(Clone, Debug)]
pub struct SeedRecord {
    pub cap: CapabilityDescriptor,
    pub reservation: ReservationRecord,
    pub bloom: Bloom,
    pub last_heartbeat_ms: u64,
    pub available: bool,
    pub probation: bool,
}

#[derive(Default)]
pub struct ClusterState {
    pub seeds: HashMap<String, SeedRecord>,
    pub queued: u32,
    pub in_flight: u32,
    pub completed: u64,
    pub drain_ema_x100: u32,
    pub sequence: u32,
}

impl ClusterState {
    pub fn tick(&mut self) -> UsageTick {
        self.sequence = self.sequence.wrapping_add(1);
        let now = now_ms();
        self.seeds.retain(|_, s| now.saturating_sub(s.last_heartbeat_ms) < 15_000);
        let active = self.seeds.values().filter(|s| s.available).count() as u16;
        let allocated = self
            .seeds
            .values()
            .filter(|s| s.reservation.used_vram_mb + s.reservation.used_ram_mb > 0)
            .count() as u16;
        let vram_alloc: u64 = self
            .seeds
            .values()
            .map(|s| s.reservation.used_vram_mb as u64)
            .sum();
        let vram_free: u64 = self
            .seeds
            .values()
            .map(|s| s.reservation.free_reserved_vram_mb() as u64)
            .sum();
        let tflops_avail: u32 = self.seeds.values().map(|s| s.cap.sustained_tflops_x10).sum();
        let t_queue = UsageTick::t_queue_from(self.queued, self.in_flight, self.drain_ema_x100.max(1));
        UsageTick {
            sequence: self.sequence,
            timestamp_ms: now,
            active_workers: active,
            allocated_workers: allocated,
            vram_allocated_mib: vram_alloc,
            vram_free_mib: vram_free,
            tflops_allocated_x10: 0,
            tflops_available_x10: tflops_avail,
            shard_saturation_permille: 0,
            queued_items: self.queued,
            in_flight_blocks: self.in_flight,
            drain_rate_x100: self.drain_ema_x100,
            t_queue_ms: t_queue,
            scope_hash: 0,
        }
    }

    pub fn snapshot_payload(&mut self) -> Vec<u8> {
        let tick = self.tick();
        let mut out = tick.encode();
        let n = self.seeds.len() as u32;
        out.extend_from_slice(&n.to_be_bytes());
        for seed in self.seeds.values() {
            out.extend_from_slice(&seed.reservation.encode());
        }
        out
    }
}

pub fn bloom_for(models: &[StoredModelAd]) -> Bloom {
    let mut b = Bloom::new(128);
    for m in models {
        b.insert(&m.model_id_hex);
        b.insert(&m.name);
    }
    b
}

pub async fn serve_usage(
    bind: String,
    port: u16,
    identity: crate::identity::Identity,
    state: Arc<Mutex<ClusterState>>,
    tick_ms: u64,
) -> Result<()> {
    let listener = TcpListener::bind((bind.as_str(), port)).await?;
    info!("nodemon usage plane on {port}");
    loop {
        let (stream, addr) = listener.accept().await?;
        let identity = identity.clone();
        let state = state.clone();
        tokio::spawn(async move {
            if let Err(e) = handle_usage(stream, identity, state, tick_ms).await {
                warn!("usage session {addr}: {e:#}");
            }
        });
    }
}

async fn handle_usage(
    stream: tokio::net::TcpStream,
    identity: crate::identity::Identity,
    state: Arc<Mutex<ClusterState>>,
    tick_ms: u64,
) -> Result<()> {
    let mut session = Session::accept(stream, &identity).await?;
    let first = session.recv_frame().await?;
    crate::allowlist::check_frame(&first)?;
    match first.frame_type {
        FrameType::HelloRegister | FrameType::Heartbeat => {
            if first.frame_type == FrameType::HelloRegister {
                let cap: CapabilityDescriptor = json_decode(&first.payload)?;
                let mut st = state.lock().await;
                let bloom = bloom_for(&cap.stored_models);
                let seed_id = u64::from_be_bytes({
                    let mut b = [0u8; 8];
                    let raw = hex::decode(&cap.ed25519_public).unwrap_or_default();
                    let n = raw.len().min(8);
                    b[..n].copy_from_slice(&raw[..n]);
                    b
                });
                st.seeds.insert(
                    cap.node_id.clone(),
                    SeedRecord {
                        reservation: ReservationRecord {
                            seed_id,
                            reserved_vram_mb: cap.reserved_vram_mb,
                            used_vram_mb: cap.used_reserved_vram_mb,
                            reserved_ram_mb: cap.reserved_ram_mb,
                            used_ram_mb: 0,
                        },
                        bloom,
                        last_heartbeat_ms: now_ms(),
                        available: true,
                        probation: true,
                        cap,
                    },
                );
            } else {
                // heartbeat payload: node_id json string or descriptor
                if let Ok(cap) = json_decode::<CapabilityDescriptor>(&first.payload) {
                    let mut st = state.lock().await;
                    if let Some(s) = st.seeds.get_mut(&cap.node_id) {
                        s.last_heartbeat_ms = now_ms();
                        s.reservation.reserved_vram_mb = cap.reserved_vram_mb;
                        s.reservation.used_vram_mb = cap.used_reserved_vram_mb;
                        s.cap = cap;
                        s.available = true;
                    }
                }
            }
            let ack = Frame::new(FrameType::Heartbeat, b"ok".to_vec());
            session.send_frame(&ack).await?;
        }
        FrameType::UsageSubscribe => {
            let snap = {
                let mut st = state.lock().await;
                st.snapshot_payload()
            };
            let mut frame = Frame::new(FrameType::UsageSnapshot, snap);
            frame.flags |= crate::frame::FLAG_USAGE;
            session.send_frame(&frame).await?;
            loop {
                tokio::time::sleep(std::time::Duration::from_millis(tick_ms.max(250))).await;
                let tick = {
                    let mut st = state.lock().await;
                    st.tick()
                };
                let frame = Frame::new(FrameType::UsageTick, tick.encode());
                if session.send_frame(&frame).await.is_err() {
                    break;
                }
            }
        }
        FrameType::CacheDigest => {
            let payload = {
                let st = state.lock().await;
                let mut out = Vec::new();
                for s in st.seeds.values() {
                    out.extend_from_slice(s.cap.node_id.as_bytes());
                    out.push(0);
                    out.extend_from_slice(s.bloom.as_bytes());
                }
                out
            };
            session.send_frame(&Frame::new(FrameType::CacheDigest, payload)).await?;
        }
        other => {
            warn!("nodemon rejected {other:?}");
        }
    }
    Ok(())
}

pub fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bloom_has_no_false_negative() {
        let mut b = Bloom::new(128);
        b.insert("model-a");
        assert!(b.maybe_contains("model-a"));
        assert!(!b.maybe_contains("definitely-absent-model-xyz"));
    }
}
