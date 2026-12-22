//! Binary wire framing: 32-byte header, payload, 4-byte CRC32C. Integers are big-endian.

use crate::{FRAME_OVERHEAD, HEADER_LEN, MAGIC, MAX_PAYLOAD, PROTOCOL_VERSION};
use thiserror::Error;

pub const FLAG_COMPRESSED: u16 = 1 << 1;
pub const FLAG_RESPONSE: u16 = 1 << 5;
pub const FLAG_AUDIT: u16 = 1 << 6;
pub const FLAG_USAGE: u16 = 1 << 7;
pub const FLAG_INLINE_WEIGHTS_RETIRED: u16 = 1 << 8;
pub const FLAG_MODEL_REF: u16 = 1 << 9;

pub const DTYPE_FP32: u8 = 0;
pub const DTYPE_FP16: u8 = 1;
pub const DTYPE_BF16: u8 = 2;
pub const DTYPE_INT8: u8 = 3;
pub const DTYPE_INT4: u8 = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum FrameType {
    HelloRegister = 0x01,
    ShardManifestRetired = 0x02,
    WorkUnit = 0x03,
    WorkResult = 0x04,
    AuditChallenge = 0x05,
    AuditProof = 0x06,
    CancelReassign = 0x07,
    CreditReceiptRetired = 0x08,
    Heartbeat = 0x09,
    UsageSubscribe = 0x0A,
    UsageTick = 0x0B,
    UsageSnapshot = 0x0C,
    UsageUnsubscribe = 0x0D,
    CacheMiss = 0x0E,
    CacheDigest = 0x0F,
    ModelPieceRequest = 0x10,
    ModelPiece = 0x11,
    Announce = 0x12,
    AnnouncePull = 0x13,
    AnnounceList = 0x14,
}

impl FrameType {
    pub fn from_u8(v: u8) -> Option<Self> {
        Some(match v {
            0x01 => Self::HelloRegister,
            0x02 => Self::ShardManifestRetired,
            0x03 => Self::WorkUnit,
            0x04 => Self::WorkResult,
            0x05 => Self::AuditChallenge,
            0x06 => Self::AuditProof,
            0x07 => Self::CancelReassign,
            0x08 => Self::CreditReceiptRetired,
            0x09 => Self::Heartbeat,
            0x0A => Self::UsageSubscribe,
            0x0B => Self::UsageTick,
            0x0C => Self::UsageSnapshot,
            0x0D => Self::UsageUnsubscribe,
            0x0E => Self::CacheMiss,
            0x0F => Self::CacheDigest,
            0x10 => Self::ModelPieceRequest,
            0x11 => Self::ModelPiece,
            0x12 => Self::Announce,
            0x13 => Self::AnnouncePull,
            0x14 => Self::AnnounceList,
            _ => return None,
        })
    }

    pub fn is_retired(self) -> bool {
        matches!(self, Self::ShardManifestRetired | Self::CreditReceiptRetired)
    }

    pub fn is_usage_plane(self) -> bool {
        matches!(
            self,
            Self::UsageSubscribe
                | Self::UsageTick
                | Self::UsageSnapshot
                | Self::UsageUnsubscribe
                | Self::CacheDigest
                | Self::Heartbeat
        )
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Frame {
    pub version: u8,
    pub frame_type: FrameType,
    pub flags: u16,
    pub stream_id: u32,
    pub job_id: u64,
    pub block_id: u64,
    pub payload: Vec<u8>,
}

impl Frame {
    pub fn new(frame_type: FrameType, payload: Vec<u8>) -> Self {
        let mut flags = 0u16;
        if frame_type.is_usage_plane() {
            flags |= FLAG_USAGE;
        }
        if matches!(
            frame_type,
            FrameType::WorkResult
                | FrameType::AuditProof
                | FrameType::CacheMiss
                | FrameType::ModelPiece
                | FrameType::AnnounceList
        ) {
            flags |= FLAG_RESPONSE;
        }
        if matches!(frame_type, FrameType::AuditChallenge | FrameType::AuditProof) {
            flags |= FLAG_AUDIT;
        }
        if matches!(frame_type, FrameType::WorkUnit) {
            flags |= FLAG_MODEL_REF;
        }
        Self {
            version: PROTOCOL_VERSION,
            frame_type,
            flags,
            stream_id: 0,
            job_id: 0,
            block_id: 0,
            payload,
        }
    }

    pub fn dtype(&self) -> u8 {
        ((self.flags >> 2) & 0b111) as u8
    }

    pub fn set_dtype(&mut self, dtype: u8) {
        self.flags = (self.flags & !(0b111 << 2)) | (((dtype as u16) & 0b111) << 2);
    }

    pub fn encode(&self) -> Result<Vec<u8>, FrameError> {
        if self.payload.len() as u32 > MAX_PAYLOAD {
            return Err(FrameError::PayloadTooLarge(self.payload.len() as u32));
        }
        if self.flags & FLAG_INLINE_WEIGHTS_RETIRED != 0 {
            return Err(FrameError::RetiredFlag);
        }
        let mut buf = Vec::with_capacity(FRAME_OVERHEAD + self.payload.len());
        buf.extend_from_slice(&MAGIC.to_be_bytes());
        buf.push(self.version);
        buf.push(self.frame_type as u8);
        buf.extend_from_slice(&self.flags.to_be_bytes());
        buf.extend_from_slice(&self.stream_id.to_be_bytes());
        buf.extend_from_slice(&self.job_id.to_be_bytes());
        buf.extend_from_slice(&self.block_id.to_be_bytes());
        buf.extend_from_slice(&(self.payload.len() as u32).to_be_bytes());
        buf.extend_from_slice(&self.payload);
        let crc = crc32c::crc32c(&buf);
        buf.extend_from_slice(&crc.to_be_bytes());
        Ok(buf)
    }

    pub fn decode(buf: &[u8]) -> Result<Self, FrameError> {
        if buf.len() < FRAME_OVERHEAD {
            return Err(FrameError::Truncated);
        }
        let magic = read_u32(buf, 0)?;
        if magic != MAGIC {
            return Err(FrameError::BadMagic(magic));
        }
        let version = buf[4];
        if version != PROTOCOL_VERSION {
            return Err(FrameError::BadVersion(version));
        }
        let frame_type = FrameType::from_u8(buf[5]).ok_or(FrameError::UnknownType(buf[5]))?;
        let flags = read_u16(buf, 6)?;
        if flags & FLAG_INLINE_WEIGHTS_RETIRED != 0 {
            return Err(FrameError::RetiredFlag);
        }
        let stream_id = read_u32(buf, 8)?;
        let job_id = read_u64(buf, 12)?;
        let block_id = read_u64(buf, 20)?;
        let payload_len = read_u32(buf, 28)?;
        if payload_len > MAX_PAYLOAD {
            return Err(FrameError::PayloadTooLarge(payload_len));
        }
        let total = FRAME_OVERHEAD + payload_len as usize;
        if buf.len() < total {
            return Err(FrameError::Truncated);
        }
        let crc_got = read_u32(buf, HEADER_LEN + payload_len as usize)?;
        let crc_exp = crc32c::crc32c(&buf[..HEADER_LEN + payload_len as usize]);
        if crc_got != crc_exp {
            return Err(FrameError::BadCrc);
        }
        let payload = buf[HEADER_LEN..HEADER_LEN + payload_len as usize].to_vec();
        Ok(Self {
            version,
            frame_type,
            flags,
            stream_id,
            job_id,
            block_id,
            payload,
        })
    }
}

/// Length-prefixed reader helper: returns the full frame length once the header is present.
pub fn frame_len_from_header(header: &[u8]) -> Result<usize, FrameError> {
    if header.len() < HEADER_LEN {
        return Err(FrameError::Truncated);
    }
    let payload_len = read_u32(header, 28)?;
    if payload_len > MAX_PAYLOAD {
        return Err(FrameError::PayloadTooLarge(payload_len));
    }
    Ok(FRAME_OVERHEAD + payload_len as usize)
}

pub fn read_u16(buf: &[u8], off: usize) -> Result<u16, FrameError> {
    buf.get(off..off + 2)
        .ok_or(FrameError::Truncated)
        .map(|s| u16::from_be_bytes(s.try_into().unwrap()))
}

pub fn read_u32(buf: &[u8], off: usize) -> Result<u32, FrameError> {
    buf.get(off..off + 4)
        .ok_or(FrameError::Truncated)
        .map(|s| u32::from_be_bytes(s.try_into().unwrap()))
}

pub fn read_u64(buf: &[u8], off: usize) -> Result<u64, FrameError> {
    buf.get(off..off + 8)
        .ok_or(FrameError::Truncated)
        .map(|s| u64::from_be_bytes(s.try_into().unwrap()))
}

pub fn put_u16(buf: &mut Vec<u8>, v: u16) {
    buf.extend_from_slice(&v.to_be_bytes());
}
pub fn put_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_be_bytes());
}
pub fn put_u64(buf: &mut Vec<u8>, v: u64) {
    buf.extend_from_slice(&v.to_be_bytes());
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum FrameError {
    #[error("truncated frame")]
    Truncated,
    #[error("bad magic {0:#x}")]
    BadMagic(u32),
    #[error("unsupported version {0}")]
    BadVersion(u8),
    #[error("unknown frame type {0:#x}")]
    UnknownType(u8),
    #[error("payload too large: {0}")]
    PayloadTooLarge(u32),
    #[error("crc32c mismatch")]
    BadCrc,
    #[error("retired inline-weights flag is set")]
    RetiredFlag,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_and_crc() {
        let mut f = Frame::new(FrameType::WorkUnit, b"hello".to_vec());
        f.stream_id = 9;
        f.job_id = 0x1111;
        f.block_id = 0x2222;
        f.set_dtype(DTYPE_FP16);
        let enc = f.encode().unwrap();
        assert_eq!(enc.len(), FRAME_OVERHEAD + 5);
        assert_eq!(&enc[0..4], b"TAI1");
        let dec = Frame::decode(&enc).unwrap();
        assert_eq!(dec.payload, b"hello");
        assert_eq!(dec.dtype(), DTYPE_FP16);
        assert_eq!(dec.flags & FLAG_MODEL_REF, FLAG_MODEL_REF);
        let mut bad = enc.clone();
        let last = bad.len() - 1;
        bad[last] ^= 0xff;
        assert_eq!(Frame::decode(&bad).unwrap_err(), FrameError::BadCrc);
    }

    #[test]
    fn rejects_retired_inline_flag() {
        let mut f = Frame::new(FrameType::WorkUnit, vec![]);
        f.flags |= FLAG_INLINE_WEIGHTS_RETIRED;
        assert_eq!(f.encode().unwrap_err(), FrameError::RetiredFlag);
    }
}
