//! TorrentAI v1: requester-led distributed compute over stored open-weight models.
//! Copyright 2026 Michael Brue
//! Licensed under the Apache License, Version 2.0.

pub mod agent;
pub mod allowlist;
pub mod backend;
pub mod config;
pub mod coordinator;
pub mod debt;
pub mod catalog;
pub mod discovery;
pub mod frame;
pub mod gguf;
pub mod gpu;
pub mod identity;
pub mod idkey;
pub mod journal;
pub mod link;
pub mod mcp;
pub mod messages;
pub mod models;
pub mod nodemon;
pub mod noise;
pub mod parser;
pub mod quant;
pub mod quic;
pub mod qwen;
pub mod relay;
pub mod runtime;
pub mod seed;
pub mod setup;
pub mod smoke;
pub mod splitter;
pub mod trust;
pub mod verify;

pub const PROTOCOL_VERSION: u8 = 1;
pub const MAGIC: u32 = 0x5441_4931; // ASCII "TAI1"
pub const HEADER_LEN: usize = 32;
pub const FRAME_OVERHEAD: usize = 36; // header + CRC32C
pub const MAX_PAYLOAD: u32 = 64 * 1024 * 1024;
