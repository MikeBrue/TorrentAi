//! Command allowlist. Applied after the handshake on every connection, trusted or not.

use crate::frame::{Frame, FrameType};
use thiserror::Error;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum AllowlistError {
    #[error("unknown or retired frame type {0:?}")]
    Rejected(FrameType),
    #[error("unknown frame type byte")]
    Unknown,
    #[error("opcode {0} is outside the fixed tensor set")]
    BadOpcode(u8),
}

/// Fixed tensor opcodes accepted in WORK_UNIT.
pub const OPCODE_GEMM: u8 = 1;
pub const OPCODE_ATTENTION: u8 = 2;
pub const OPCODE_NORM: u8 = 3;
pub const OPCODE_ACTIVATION: u8 = 4;
pub const OPCODE_ELEMENTWISE: u8 = 5;
pub const OPCODE_FUSED_STACK: u8 = 6;
pub const OPCODE_PREFILL: u8 = 7;
pub const OPCODE_EMBED: u8 = 8;
pub const OPCODE_SCORE: u8 = 9;

pub fn opcode_allowed(op: u8) -> bool {
    matches!(
        op,
        OPCODE_GEMM
            | OPCODE_ATTENTION
            | OPCODE_NORM
            | OPCODE_ACTIVATION
            | OPCODE_ELEMENTWISE
            | OPCODE_FUSED_STACK
            | OPCODE_PREFILL
            | OPCODE_EMBED
            | OPCODE_SCORE
    )
}

pub fn opcode_is_pure_gemm(op: u8) -> bool {
    op == OPCODE_GEMM
}

pub fn opcode_is_fused(op: u8) -> bool {
    matches!(
        op,
        OPCODE_ATTENTION
            | OPCODE_NORM
            | OPCODE_ACTIVATION
            | OPCODE_FUSED_STACK
            | OPCODE_PREFILL
            | OPCODE_EMBED
            | OPCODE_SCORE
    )
}

pub fn check_frame(frame: &Frame) -> Result<(), AllowlistError> {
    if frame.frame_type.is_retired() {
        return Err(AllowlistError::Rejected(frame.frame_type));
    }
    match frame.frame_type {
        FrameType::HelloRegister
        | FrameType::WorkUnit
        | FrameType::WorkResult
        | FrameType::AuditChallenge
        | FrameType::AuditProof
        | FrameType::CancelReassign
        | FrameType::Heartbeat
        | FrameType::UsageSubscribe
        | FrameType::UsageTick
        | FrameType::UsageSnapshot
        | FrameType::UsageUnsubscribe
        | FrameType::CacheMiss
        | FrameType::CacheDigest
        | FrameType::ModelPieceRequest
        | FrameType::ModelPiece
        | FrameType::Announce
        | FrameType::AnnouncePull
        | FrameType::AnnounceList => Ok(()),
        other => Err(AllowlistError::Rejected(other)),
    }
}

pub fn check_work_opcode(opcode: u8) -> Result<(), AllowlistError> {
    if opcode_allowed(opcode) {
        Ok(())
    } else {
        Err(AllowlistError::BadOpcode(opcode))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::Frame;

    #[test]
    fn retired_types_are_rejected() {
        let f = Frame::new(FrameType::CreditReceiptRetired, vec![]);
        assert!(check_frame(&f).is_err());
        let f = Frame::new(FrameType::ShardManifestRetired, vec![]);
        assert!(check_frame(&f).is_err());
    }

    #[test]
    fn unknown_opcode_rejected() {
        assert!(check_work_opcode(99).is_err());
        assert!(check_work_opcode(OPCODE_GEMM).is_ok());
    }

    #[test]
    fn discovery_types_are_allowed_and_retired_types_stay_retired() {
        assert!(check_frame(&Frame::new(FrameType::Announce, vec![])).is_ok());
        assert!(check_frame(&Frame::new(FrameType::AnnouncePull, vec![])).is_ok());
        assert!(check_frame(&Frame::new(FrameType::AnnounceList, vec![])).is_ok());
        assert!(check_frame(&Frame::new(FrameType::ShardManifestRetired, vec![])).is_err());
        assert!(check_frame(&Frame::new(FrameType::CreditReceiptRetired, vec![])).is_err());
    }
}
