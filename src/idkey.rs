//! Composite work idkey: job_id (128) | chunk_id (64) | attempt_no (16) | optional input_hash (256).

use crate::frame::{read_u16, read_u64, FrameError};
use blake3::Hasher;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

pub const IDKEY_LEN: usize = 26;
pub const IDKEY_WITH_HASH_LEN: usize = 58;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ChunkId {
    pub stage_idx: u16,
    pub dag_node_id: u32, // 24-bit
    pub slice_idx: u32,   // 24-bit
}

impl ChunkId {
    pub fn new(stage_idx: u16, dag_node_id: u32, slice_idx: u32) -> Self {
        Self {
            stage_idx,
            dag_node_id: dag_node_id & 0x00ff_ffff,
            slice_idx: slice_idx & 0x00ff_ffff,
        }
    }

    pub fn pack(self) -> u64 {
        ((self.stage_idx as u64) << 48)
            | ((self.dag_node_id as u64 & 0x00ff_ffff) << 24)
            | (self.slice_idx as u64 & 0x00ff_ffff)
    }

    pub fn unpack(v: u64) -> Self {
        Self {
            stage_idx: (v >> 48) as u16,
            dag_node_id: ((v >> 24) & 0x00ff_ffff) as u32,
            slice_idx: (v & 0x00ff_ffff) as u32,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct WorkIdKey {
    pub job_id: [u8; 16],
    pub chunk_id: ChunkId,
    pub attempt_no: u16,
    pub input_hash: Option<[u8; 32]>,
}

impl WorkIdKey {
    pub fn new(job: Uuid, chunk_id: ChunkId, attempt_no: u16) -> Self {
        Self {
            job_id: *job.as_bytes(),
            chunk_id,
            attempt_no,
            input_hash: None,
        }
    }

    pub fn job_uuid(&self) -> Uuid {
        Uuid::from_bytes(self.job_id)
    }

    /// First 8 bytes of the 128-bit job id, used as the frame-header routing handle.
    pub fn header_job_id(&self) -> u64 {
        u64::from_be_bytes(self.job_id[0..8].try_into().unwrap())
    }

    pub fn header_block_id(&self) -> u64 {
        self.chunk_id.pack()
    }

    pub fn dedup_key(&self) -> ([u8; 16], u64) {
        (self.job_id, self.chunk_id.pack())
    }

    /// Work payloads always carry the 58-byte form. A missing hash is encoded as 32 zero bytes.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(IDKEY_WITH_HASH_LEN);
        out.extend_from_slice(&self.job_id);
        out.extend_from_slice(&self.chunk_id.pack().to_be_bytes());
        out.extend_from_slice(&self.attempt_no.to_be_bytes());
        out.extend_from_slice(&self.input_hash.unwrap_or([0u8; 32]));
        out
    }

    pub fn decode(buf: &[u8]) -> Result<(Self, usize), FrameError> {
        if buf.len() < IDKEY_WITH_HASH_LEN {
            return Err(FrameError::Truncated);
        }
        let mut job_id = [0u8; 16];
        job_id.copy_from_slice(&buf[0..16]);
        let chunk_id = ChunkId::unpack(read_u64(buf, 16)?);
        let attempt_no = read_u16(buf, 24)?;
        let mut h = [0u8; 32];
        h.copy_from_slice(&buf[26..58]);
        let input_hash = if h == [0u8; 32] { None } else { Some(h) };
        Ok((
            Self {
                job_id,
                chunk_id,
                attempt_no,
                input_hash,
            },
            IDKEY_WITH_HASH_LEN,
        ))
    }

    pub fn compute_input_hash(
        opcode: u8,
        input: &[u8],
        model_id: &[u8; 32],
        layer_start: u16,
        layer_end: u16,
    ) -> [u8; 32] {
        let mut hasher = Hasher::new();
        hasher.update(&[opcode]);
        hasher.update(input);
        hasher.update(model_id);
        hasher.update(&layer_start.to_be_bytes());
        hasher.update(&layer_end.to_be_bytes());
        *hasher.finalize().as_bytes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunk_id_roundtrip() {
        let c = ChunkId::new(3, 0x00ab_cdef, 0x0012_3456);
        assert_eq!(ChunkId::unpack(c.pack()), c);
    }

    #[test]
    fn idkey_roundtrip_with_hash() {
        let mut key = WorkIdKey::new(Uuid::now_v7(), ChunkId::new(1, 2, 3), 4);
        key.input_hash = Some([7u8; 32]);
        let enc = key.encode();
        assert_eq!(enc.len(), IDKEY_WITH_HASH_LEN);
        let (dec, n) = WorkIdKey::decode(&enc).unwrap();
        assert_eq!(n, IDKEY_WITH_HASH_LEN);
        assert_eq!(dec, key);
        let bare = WorkIdKey::new(Uuid::now_v7(), ChunkId::new(0, 0, 0), 0);
        let (dec2, _) = WorkIdKey::decode(&bare.encode()).unwrap();
        assert_eq!(dec2.input_hash, None);
    }
}
