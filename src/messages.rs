//! Message payload codecs for the v1 frame types.

use crate::frame::{read_u16, read_u32, read_u64, FrameError};
use crate::idkey::WorkIdKey;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CapabilityDescriptor {
    pub node_id: String,
    pub ed25519_public: String,
    pub role: String,
    pub hostname: String,
    pub gpu_model: String,
    pub vram_mb: u32,
    pub ram_mb: u32,
    pub sustained_tflops_x10: u32,
    pub reserved_vram_mb: u32,
    pub reserved_ram_mb: u32,
    /// Free VRAM reported by detection. Zero when no GPU was detected.
    #[serde(default)]
    pub vram_free_mb: u32,
    #[serde(default)]
    pub used_reserved_vram_mb: u32,
    #[serde(default)]
    pub free_reserved_vram_mb: u32,
    pub stored_models: Vec<StoredModelAd>,
    pub protocol_version: u8,
    pub trust_score: u16,
    pub temperature_c: u16,
    pub idle: bool,
    pub listen_host: String,
    pub data_port: u16,
    pub usage_port: u16,
    pub rtt_ms_ema: u32,
    pub uplink_mbps_ema: u32,
    pub downlink_mbps_ema: u32,
    /// Relay route learned from discovery. Empty when the existing coordinator directory supplied a listen host.
    #[serde(default)]
    pub relay_route: String,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct StoredModelAd {
    pub model_id_hex: String,
    pub name: String,
    pub precision: String,
    pub content_hash_hex: String,
    pub hot_in_memory: bool,
    pub bytes: u64,
}

#[derive(Clone, Debug)]
pub struct WorkUnit {
    pub idkey: WorkIdKey,
    pub model_id: [u8; 32],
    pub layer_start: u16,
    pub layer_end: u16,
    pub opcode: u8,
    pub dtype: u8,
    pub shape: Vec<u32>,
    pub deadline_ms: u32,
    pub lease_ms: u32,
    pub input: Vec<u8>,
}

impl WorkUnit {
    pub fn encode(&self) -> Vec<u8> {
        let mut out = self.idkey.encode();
        out.extend_from_slice(&self.model_id);
        out.extend_from_slice(&self.layer_start.to_be_bytes());
        out.extend_from_slice(&self.layer_end.to_be_bytes());
        out.push(self.opcode);
        out.push(self.dtype);
        out.push(self.shape.len() as u8);
        for d in &self.shape {
            out.extend_from_slice(&d.to_be_bytes());
        }
        out.extend_from_slice(&self.deadline_ms.to_be_bytes());
        out.extend_from_slice(&self.lease_ms.to_be_bytes());
        out.extend_from_slice(&(self.input.len() as u32).to_be_bytes());
        out.extend_from_slice(&self.input);
        out
    }

    pub fn decode(buf: &[u8]) -> Result<Self, FrameError> {
        let (idkey, mut off) = WorkIdKey::decode(buf)?;
        if buf.len() < off + 32 + 2 + 2 + 1 + 1 + 1 {
            return Err(FrameError::Truncated);
        }
        let mut model_id = [0u8; 32];
        model_id.copy_from_slice(&buf[off..off + 32]);
        off += 32;
        let layer_start = read_u16(buf, off)?;
        off += 2;
        let layer_end = read_u16(buf, off)?;
        off += 2;
        let opcode = buf[off];
        off += 1;
        let dtype = buf[off];
        off += 1;
        let rank = buf[off] as usize;
        off += 1;
        let mut shape = Vec::with_capacity(rank);
        for _ in 0..rank {
            shape.push(read_u32(buf, off)?);
            off += 4;
        }
        let deadline_ms = read_u32(buf, off)?;
        off += 4;
        let lease_ms = read_u32(buf, off)?;
        off += 4;
        let input_len = read_u32(buf, off)? as usize;
        off += 4;
        if buf.len() < off + input_len {
            return Err(FrameError::Truncated);
        }
        let input = buf[off..off + input_len].to_vec();
        Ok(Self {
            idkey,
            model_id,
            layer_start,
            layer_end,
            opcode,
            dtype,
            shape,
            deadline_ms,
            lease_ms,
            input,
        })
    }
}

#[derive(Clone, Debug)]
pub struct WorkResult {
    pub idkey: WorkIdKey,
    pub status: u8, // 0 ok, 1 error
    pub error_code: u16,
    pub dtype: u8,
    pub shape: Vec<u32>,
    pub output: Vec<u8>,
}

impl WorkResult {
    pub fn encode(&self) -> Vec<u8> {
        let mut out = self.idkey.encode();
        out.push(self.status);
        out.extend_from_slice(&self.error_code.to_be_bytes());
        out.push(self.dtype);
        out.push(self.shape.len() as u8);
        for d in &self.shape {
            out.extend_from_slice(&d.to_be_bytes());
        }
        out.extend_from_slice(&(self.output.len() as u32).to_be_bytes());
        out.extend_from_slice(&self.output);
        out
    }

    pub fn decode(buf: &[u8]) -> Result<Self, FrameError> {
        let (idkey, mut off) = WorkIdKey::decode(buf)?;
        if buf.len() < off + 1 + 2 + 1 + 1 {
            return Err(FrameError::Truncated);
        }
        let status = buf[off];
        off += 1;
        let error_code = read_u16(buf, off)?;
        off += 2;
        let dtype = buf[off];
        off += 1;
        let rank = buf[off] as usize;
        off += 1;
        let mut shape = Vec::with_capacity(rank);
        for _ in 0..rank {
            shape.push(read_u32(buf, off)?);
            off += 4;
        }
        let out_len = read_u32(buf, off)? as usize;
        off += 4;
        if buf.len() < off + out_len {
            return Err(FrameError::Truncated);
        }
        Ok(Self {
            idkey,
            status,
            error_code,
            dtype,
            shape,
            output: buf[off..off + out_len].to_vec(),
        })
    }
}

#[derive(Clone, Debug)]
pub struct AuditChallenge {
    pub idkey: WorkIdKey,
    pub seed: [u8; 32],
    pub round: u16,
    pub model_id: [u8; 32],
    pub layer_start: u16,
    pub layer_end: u16,
    pub opcode: u8,
}

impl AuditChallenge {
    pub fn encode(&self) -> Vec<u8> {
        let mut out = self.idkey.encode();
        out.extend_from_slice(&self.seed);
        out.extend_from_slice(&self.round.to_be_bytes());
        out.extend_from_slice(&self.model_id);
        out.extend_from_slice(&self.layer_start.to_be_bytes());
        out.extend_from_slice(&self.layer_end.to_be_bytes());
        out.push(self.opcode);
        out
    }

    pub fn decode(buf: &[u8]) -> Result<Self, FrameError> {
        let (idkey, mut off) = WorkIdKey::decode(buf)?;
        if buf.len() < off + 32 + 2 + 32 + 2 + 2 + 1 {
            return Err(FrameError::Truncated);
        }
        let mut seed = [0u8; 32];
        seed.copy_from_slice(&buf[off..off + 32]);
        off += 32;
        let round = read_u16(buf, off)?;
        off += 2;
        let mut model_id = [0u8; 32];
        model_id.copy_from_slice(&buf[off..off + 32]);
        off += 32;
        let layer_start = read_u16(buf, off)?;
        off += 2;
        let layer_end = read_u16(buf, off)?;
        off += 2;
        let opcode = buf[off];
        Ok(Self {
            idkey,
            seed,
            round,
            model_id,
            layer_start,
            layer_end,
            opcode,
        })
    }
}

#[derive(Clone, Debug)]
pub struct AuditProof {
    pub idkey: WorkIdKey,
    pub round: u16,
    pub vector: Vec<u8>,
}

impl AuditProof {
    pub fn encode(&self) -> Vec<u8> {
        let mut out = self.idkey.encode();
        out.extend_from_slice(&self.round.to_be_bytes());
        out.extend_from_slice(&(self.vector.len() as u32).to_be_bytes());
        out.extend_from_slice(&self.vector);
        out
    }

    pub fn decode(buf: &[u8]) -> Result<Self, FrameError> {
        let (idkey, mut off) = WorkIdKey::decode(buf)?;
        let round = read_u16(buf, off)?;
        off += 2;
        let n = read_u32(buf, off)? as usize;
        off += 4;
        if buf.len() < off + n {
            return Err(FrameError::Truncated);
        }
        Ok(Self {
            idkey,
            round,
            vector: buf[off..off + n].to_vec(),
        })
    }
}

#[derive(Clone, Debug)]
pub struct Cancel {
    pub idkey: WorkIdKey,
}

impl Cancel {
    pub fn encode(&self) -> Vec<u8> {
        self.idkey.encode()
    }
    pub fn decode(buf: &[u8]) -> Result<Self, FrameError> {
        let (idkey, _) = WorkIdKey::decode(buf)?;
        Ok(Self { idkey })
    }
}

#[derive(Clone, Debug)]
pub struct CacheMiss {
    pub idkey: WorkIdKey,
    pub model_id: [u8; 32],
}

impl CacheMiss {
    pub fn encode(&self) -> Vec<u8> {
        let mut out = self.idkey.encode();
        out.extend_from_slice(&self.model_id);
        out
    }
    pub fn decode(buf: &[u8]) -> Result<Self, FrameError> {
        let (idkey, off) = WorkIdKey::decode(buf)?;
        if buf.len() < off + 32 {
            return Err(FrameError::Truncated);
        }
        let mut model_id = [0u8; 32];
        model_id.copy_from_slice(&buf[off..off + 32]);
        Ok(Self { idkey, model_id })
    }
}

/// Compact 64-byte USAGE_TICK / USAGE_SNAPSHOT cluster totals.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct UsageTick {
    pub sequence: u32,
    pub timestamp_ms: u64,
    pub active_workers: u16,
    pub allocated_workers: u16,
    pub vram_allocated_mib: u64,
    pub vram_free_mib: u64,
    pub tflops_allocated_x10: u32,
    pub tflops_available_x10: u32,
    pub shard_saturation_permille: u16,
    pub queued_items: u32,
    pub in_flight_blocks: u32,
    pub drain_rate_x100: u32,
    pub t_queue_ms: u32,
    pub scope_hash: u32,
}

impl UsageTick {
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(64);
        out.extend_from_slice(&self.sequence.to_be_bytes());
        out.extend_from_slice(&self.timestamp_ms.to_be_bytes());
        out.extend_from_slice(&self.active_workers.to_be_bytes());
        out.extend_from_slice(&self.allocated_workers.to_be_bytes());
        out.extend_from_slice(&self.vram_allocated_mib.to_be_bytes());
        out.extend_from_slice(&self.vram_free_mib.to_be_bytes());
        out.extend_from_slice(&self.tflops_allocated_x10.to_be_bytes());
        out.extend_from_slice(&self.tflops_available_x10.to_be_bytes());
        out.extend_from_slice(&self.shard_saturation_permille.to_be_bytes());
        out.extend_from_slice(&0u16.to_be_bytes());
        out.extend_from_slice(&self.queued_items.to_be_bytes());
        out.extend_from_slice(&self.in_flight_blocks.to_be_bytes());
        out.extend_from_slice(&self.drain_rate_x100.to_be_bytes());
        out.extend_from_slice(&self.t_queue_ms.to_be_bytes());
        out.extend_from_slice(&self.scope_hash.to_be_bytes());
        debug_assert_eq!(out.len(), 64);
        out
    }

    pub fn decode(buf: &[u8]) -> Result<Self, FrameError> {
        if buf.len() < 64 {
            return Err(FrameError::Truncated);
        }
        Ok(Self {
            sequence: read_u32(buf, 0)?,
            timestamp_ms: read_u64(buf, 4)?,
            active_workers: read_u16(buf, 12)?,
            allocated_workers: read_u16(buf, 14)?,
            vram_allocated_mib: read_u64(buf, 16)?,
            vram_free_mib: read_u64(buf, 24)?,
            tflops_allocated_x10: read_u32(buf, 32)?,
            tflops_available_x10: read_u32(buf, 36)?,
            shard_saturation_permille: read_u16(buf, 40)?,
            queued_items: read_u32(buf, 44)?,
            in_flight_blocks: read_u32(buf, 48)?,
            drain_rate_x100: read_u32(buf, 52)?,
            t_queue_ms: read_u32(buf, 56)?,
            scope_hash: read_u32(buf, 60)?,
        })
    }

    pub fn t_queue_from(queued: u32, in_flight: u32, drain_x100: u32) -> u32 {
        if drain_x100 == 0 {
            return 0;
        }
        let blocks = queued as u64 + in_flight as u64;
        ((blocks * 100_000) / drain_x100 as u64) as u32
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReservationRecord {
    pub seed_id: u64,
    pub reserved_vram_mb: u32,
    pub used_vram_mb: u32,
    pub reserved_ram_mb: u32,
    pub used_ram_mb: u32,
}

impl ReservationRecord {
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(24);
        out.extend_from_slice(&self.seed_id.to_be_bytes());
        out.extend_from_slice(&self.reserved_vram_mb.to_be_bytes());
        out.extend_from_slice(&self.used_vram_mb.to_be_bytes());
        out.extend_from_slice(&self.reserved_ram_mb.to_be_bytes());
        out.extend_from_slice(&self.used_ram_mb.to_be_bytes());
        out
    }

    pub fn decode(buf: &[u8]) -> Result<Self, FrameError> {
        if buf.len() < 24 {
            return Err(FrameError::Truncated);
        }
        Ok(Self {
            seed_id: read_u64(buf, 0)?,
            reserved_vram_mb: read_u32(buf, 8)?,
            used_vram_mb: read_u32(buf, 12)?,
            reserved_ram_mb: read_u32(buf, 16)?,
            used_ram_mb: read_u32(buf, 20)?,
        })
    }

    pub fn free_reserved_vram_mb(&self) -> u32 {
        self.reserved_vram_mb.saturating_sub(self.used_vram_mb)
    }
    pub fn free_reserved_ram_mb(&self) -> u32 {
        self.reserved_ram_mb.saturating_sub(self.used_ram_mb)
    }
}

#[derive(Clone, Debug)]
pub struct ModelPieceRequest {
    pub model_hash: [u8; 32],
    pub piece_index: u32,
}

impl ModelPieceRequest {
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(36);
        out.extend_from_slice(&self.model_hash);
        out.extend_from_slice(&self.piece_index.to_be_bytes());
        out
    }
    pub fn decode(buf: &[u8]) -> Result<Self, FrameError> {
        if buf.len() < 36 {
            return Err(FrameError::Truncated);
        }
        let mut model_hash = [0u8; 32];
        model_hash.copy_from_slice(&buf[0..32]);
        Ok(Self {
            model_hash,
            piece_index: read_u32(buf, 32)?,
        })
    }
}

#[derive(Clone, Debug)]
pub struct ModelPiece {
    pub model_hash: [u8; 32],
    pub piece_index: u32,
    pub refused: bool,
    pub piece_hash: [u8; 32],
    pub data: Vec<u8>,
}

impl ModelPiece {
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&self.model_hash);
        out.extend_from_slice(&self.piece_index.to_be_bytes());
        out.push(if self.refused { 1 } else { 0 });
        out.extend_from_slice(&self.piece_hash);
        out.extend_from_slice(&(self.data.len() as u32).to_be_bytes());
        out.extend_from_slice(&self.data);
        out
    }
    pub fn decode(buf: &[u8]) -> Result<Self, FrameError> {
        if buf.len() < 32 + 4 + 1 + 32 + 4 {
            return Err(FrameError::Truncated);
        }
        let mut model_hash = [0u8; 32];
        model_hash.copy_from_slice(&buf[0..32]);
        let piece_index = read_u32(buf, 32)?;
        let refused = buf[36] != 0;
        let mut piece_hash = [0u8; 32];
        piece_hash.copy_from_slice(&buf[37..69]);
        let n = read_u32(buf, 69)? as usize;
        if buf.len() < 73 + n {
            return Err(FrameError::Truncated);
        }
        Ok(Self {
            model_hash,
            piece_index,
            refused,
            piece_hash,
            data: buf[73..73 + n].to_vec(),
        })
    }
}

pub fn json_payload<T: Serialize>(v: &T) -> Vec<u8> {
    serde_json::to_vec(v).expect("json")
}

pub fn json_decode<T: for<'de> Deserialize<'de>>(buf: &[u8]) -> Result<T, FrameError> {
    serde_json::from_slice(buf).map_err(|_| FrameError::Truncated)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::idkey::ChunkId;
    use uuid::Uuid;

    #[test]
    fn work_unit_roundtrip() {
        let wu = WorkUnit {
            idkey: WorkIdKey::new(Uuid::now_v7(), ChunkId::new(0, 1, 0), 0),
            model_id: [3u8; 32],
            layer_start: 0,
            layer_end: 2,
            opcode: 6,
            dtype: 0,
            shape: vec![2, 16],
            deadline_ms: 5000,
            lease_ms: 20000,
            input: vec![1, 2, 3, 4],
        };
        let dec = WorkUnit::decode(&wu.encode()).unwrap();
        assert_eq!(dec.input, wu.input);
        assert_eq!(dec.layer_end, 2);
        assert_eq!(dec.opcode, 6);
    }

    #[test]
    fn usage_tick_is_64_bytes() {
        let t = UsageTick {
            sequence: 1,
            timestamp_ms: 2,
            active_workers: 3,
            allocated_workers: 1,
            queued_items: 4,
            in_flight_blocks: 2,
            drain_rate_x100: 200,
            ..Default::default()
        };
        let enc = t.encode();
        assert_eq!(enc.len(), 64);
        assert_eq!(UsageTick::decode(&enc).unwrap(), t);
        assert_eq!(UsageTick::t_queue_from(4, 2, 200), 3000);
    }
}
