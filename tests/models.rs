//! Model add, seed, piece fetch, and advertisement. Uses a tiny GGUF, not a multi-GB download.

use std::sync::Arc;
use torrentai::catalog::{self, fetch_from_seeds};
use torrentai::config::{Config, PeerConfig};
use torrentai::gguf::write_tiny_qwen3;
use torrentai::identity::Identity;
use torrentai::models::sha256_file;
use torrentai::seed::{self, SeedState};
use tokio::sync::Mutex;

#[tokio::test]
async fn seed_fetch_and_advertise_verified_model() {
    let base = std::env::temp_dir().join(format!("tai-models-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();

    let gguf = base.join("tiny.gguf");
    write_tiny_qwen3(&gguf).unwrap();
    let (_, hash) = sha256_file(&gguf).unwrap();

    let mut seed_cfg = Config::loopback(base.join("seed"));
    seed_cfg.network.bind = "127.0.0.1".into();
    seed_cfg.network.data_port = 18620;
    seed_cfg.parser.backend = "heuristic".into();
    std::fs::create_dir_all(&seed_cfg.models.store_dir).unwrap();
    let manifest = catalog::seed_new(&seed_cfg, "tiny-qwen3", &gguf).unwrap();
    assert_eq!(manifest.content_hash, hash);
    assert_eq!(manifest.architecture_id, "qwen3");
    assert!(!manifest.layers.is_empty());
    assert!(manifest.tensors.iter().any(|t| t.name == "blk.0.attn_q.weight"));

    let seed_id = Identity::generate();
    let fetch_id = Identity::generate();
    seed_cfg.trust.trusted_keys = vec![fetch_id.public_hex()];
    let state = Arc::new(Mutex::new(SeedState::load(seed_cfg.clone(), seed_id.clone()).unwrap()));
    let cap = state.lock().await.descriptor();
    assert!(
        cap.stored_models.iter().any(|m| m.name == "tiny-qwen3" && m.content_hash_hex == hash),
        "verified model was not advertised: {:?}",
        cap.stored_models
    );
    let state_c = state.clone();
    tokio::spawn(async move {
        let _ = seed::serve(state_c).await;
    });
    tokio::time::sleep(std::time::Duration::from_millis(80)).await;

    let mut fetch_cfg = Config::loopback(base.join("fetcher"));
    fetch_cfg.models.store_dir = fetch_cfg.node.data_dir.join("models");
    std::fs::create_dir_all(&fetch_cfg.models.store_dir).unwrap();
    fetch_cfg.network.peers = vec![PeerConfig {
        name: "seed".into(),
        host: "127.0.0.1".into(),
        data_port: 18620,
        usage_port: 17621,
        trusted: false,
        ed25519: seed_id.public_hex(),
    }];
    fetch_cfg.trust.trusted_keys = vec![seed_id.public_hex()];
    let fetched = fetch_from_seeds(
        &fetch_cfg,
        &fetch_id,
        "tiny-qwen3",
        &hash,
        Some(&manifest.model_id_hex()),
    )
    .await
    .expect("fetch");
    assert_eq!(fetched.content_hash, hash);
    assert_eq!(fetched.model_id_hex(), manifest.model_id_hex());
    let split = catalog::split_description(&fetch_cfg.models.store_dir, "tiny-qwen3").unwrap();
    assert_eq!(split.layers.len(), 2);

    // A bad expected hash must not be stored as verified.
    let bad = fetch_from_seeds(&fetch_cfg, &fetch_id, "other", &"11".repeat(32), None).await;
    assert!(bad.is_err());

    let _ = std::fs::remove_dir_all(&base);
}
