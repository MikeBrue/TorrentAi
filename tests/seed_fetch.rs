//! A seed that receives work for a model it does not store fetches a verified copy, or returns CACHE_MISS.

use std::sync::Arc;
use torrentai::allowlist::OPCODE_EMBED;
use torrentai::catalog;
use torrentai::config::{Config, PeerConfig};
use torrentai::frame::{Frame, FrameType};
use torrentai::gguf::write_tiny_qwen3;
use torrentai::identity::Identity;
use torrentai::idkey::{ChunkId, WorkIdKey};
use torrentai::messages::{CacheMiss, WorkResult, WorkUnit};
use torrentai::models::sha256_file;
use torrentai::quic;
use torrentai::seed::{self, SeedState};
use tokio::sync::Mutex;
use uuid::Uuid;

fn work_unit(model_id: [u8; 32], layers: u16) -> WorkUnit {
    let mut input = Vec::new();
    for t in [1u32, 2, 3, 4] {
        input.extend_from_slice(&t.to_le_bytes());
    }
    WorkUnit {
        idkey: WorkIdKey::new(Uuid::now_v7(), ChunkId::new(0, 0, 0), 0),
        model_id,
        layer_start: 0,
        layer_end: layers,
        opcode: OPCODE_EMBED,
        dtype: 0,
        shape: vec![4],
        deadline_ms: 30_000,
        lease_ms: 20_000,
        input,
    }
}

#[tokio::test]
async fn seed_fetches_missing_model_then_runs() {
    let base = std::env::temp_dir().join(format!("tai-seed-fetch-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();

    let gguf = base.join("tiny.gguf");
    write_tiny_qwen3(&gguf).unwrap();
    let (_, hash) = sha256_file(&gguf).unwrap();

    let holder_port = 19620;
    let worker_port = 19630;

    let holder_id = Identity::generate();
    let worker_id = Identity::generate();
    let client_id = Identity::generate();

    let mut holder_cfg = Config::loopback(base.join("holder"));
    holder_cfg.network.bind = "127.0.0.1".into();
    holder_cfg.network.data_port = holder_port;
    catalog::seed_new(&holder_cfg, "tiny-qwen3", &gguf).unwrap();
    let manifest = catalog::split_description(&holder_cfg.models.store_dir, "tiny-qwen3").unwrap();
    assert_eq!(manifest.content_hash, hash);

    let mut worker_cfg = Config::loopback(base.join("worker"));
    worker_cfg.network.bind = "127.0.0.1".into();
    worker_cfg.network.data_port = worker_port;
    worker_cfg.network.peers = vec![PeerConfig {
        name: "holder".into(),
        host: "127.0.0.1".into(),
        data_port: holder_port,
        usage_port: 19621,
        trusted: false,
        ed25519: holder_id.public_hex(),
    }];
    worker_cfg.trust.trusted_keys = vec![holder_id.public_hex(), client_id.public_hex()];
    holder_cfg.trust.trusted_keys = vec![worker_id.public_hex()];

    let holder = Arc::new(Mutex::new(
        SeedState::load(holder_cfg, holder_id.clone()).unwrap(),
    ));
    let worker = Arc::new(Mutex::new(
        SeedState::load(worker_cfg.clone(), worker_id.clone()).unwrap(),
    ));
    assert!(worker.lock().await.descriptor().stored_models.is_empty());

    let holder_c = holder.clone();
    tokio::spawn(async move {
        let _ = seed::serve(holder_c).await;
    });
    let worker_c = worker.clone();
    tokio::spawn(async move {
        let _ = seed::serve(worker_c).await;
    });
    tokio::time::sleep(std::time::Duration::from_millis(150)).await;

    let mut session = quic::connect("127.0.0.1", worker_port, &client_id)
        .await
        .expect("trusted client QUIC");
    assert_eq!(session.peer_ed25519, worker_id.public_bytes());
    let wu = work_unit(manifest.model_id(), manifest.architecture.n_layers as u16);
    session
        .send_frame(&Frame::new(FrameType::WorkUnit, wu.encode()))
        .await
        .unwrap();
    let reply = session.recv_frame().await.unwrap();
    assert_eq!(reply.frame_type, FrameType::WorkResult);
    let result = WorkResult::decode(&reply.payload).unwrap();
    assert_eq!(result.status, 0, "seed fetch should run the work");
    assert!(!result.output.is_empty());

    let stored = catalog::verified_models(&worker_cfg.models.store_dir).unwrap();
    assert!(
        stored.iter().any(|(_, m, _)| m.content_hash == hash),
        "worker should store the verified copy it fetched"
    );
    let _ = std::fs::remove_dir_all(&base);
}

#[tokio::test]
async fn seed_returns_cache_miss_when_fetch_fails() {
    let base = std::env::temp_dir().join(format!("tai-seed-miss-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();

    let worker_port = 19640;
    let worker_id = Identity::generate();
    let client_id = Identity::generate();
    let mut worker_cfg = Config::loopback(base.join("worker"));
    worker_cfg.network.bind = "127.0.0.1".into();
    worker_cfg.network.data_port = worker_port;
    worker_cfg.trust.trusted_keys = vec![client_id.public_hex()];

    let worker = Arc::new(Mutex::new(
        SeedState::load(worker_cfg, worker_id.clone()).unwrap(),
    ));
    let worker_c = worker.clone();
    tokio::spawn(async move {
        let _ = seed::serve(worker_c).await;
    });
    tokio::time::sleep(std::time::Duration::from_millis(150)).await;

    let mut session = quic::connect("127.0.0.1", worker_port, &client_id)
        .await
        .expect("trusted client QUIC");
    let wu = work_unit([7u8; 32], 1);
    session
        .send_frame(&Frame::new(FrameType::WorkUnit, wu.encode()))
        .await
        .unwrap();
    let reply = session.recv_frame().await.unwrap();
    assert_eq!(reply.frame_type, FrameType::CacheMiss);
    let miss = CacheMiss::decode(&reply.payload).unwrap();
    assert_eq!(miss.model_id, [7u8; 32]);
    let _ = std::fs::remove_dir_all(&base);
}
