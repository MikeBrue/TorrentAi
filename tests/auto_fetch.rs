//! A job that names a model the requester does not store fetches it before splitting.

use std::sync::Arc;
use torrentai::agent::{heartbeat_loop, Requester};
use torrentai::catalog;
use torrentai::config::{Config, PeerConfig};
use torrentai::coordinator::{self, Registry};
use torrentai::gguf::write_tiny_qwen3;
use torrentai::identity::Identity;
use torrentai::models::sha256_file;
use torrentai::seed::{self, SeedState};
use tokio::sync::Mutex;

#[tokio::test]
async fn job_fetches_missing_model_before_split() {
    let base = std::env::temp_dir().join(format!("tai-autofetch-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();

    let gguf = base.join("tiny.gguf");
    write_tiny_qwen3(&gguf).unwrap();
    let (_, hash) = sha256_file(&gguf).unwrap();

    let coord_port = 19422;
    let seed_port = 19420;

    let mut seed_cfg = Config::loopback(base.join("seed"));
    seed_cfg.network.bind = "127.0.0.1".into();
    seed_cfg.network.data_port = seed_port;
    seed_cfg.network.coordinator = "127.0.0.1".into();
    seed_cfg.network.coordinator_port = coord_port;
    seed_cfg.network.nodemon = "127.0.0.1".into();
    seed_cfg.network.nodemon_port = 19421;
    seed_cfg.parser.backend = "heuristic".into();
    catalog::seed_new(&seed_cfg, "tiny-qwen3", &gguf).unwrap();

    let mut req_cfg = Config::loopback(base.join("requester"));
    req_cfg.models.store_dir = req_cfg.node.data_dir.join("models");
    req_cfg.network.coordinator = "127.0.0.1".into();
    req_cfg.network.coordinator_port = coord_port;
    req_cfg.network.data_port = 19430;
    req_cfg.parser.backend = "heuristic".into();
    req_cfg.parser.model_path = req_cfg.models.store_dir.join("missing.gguf");

    let seed_id = Identity::generate();
    let req_id = Identity::generate();
    seed_cfg.trust.trusted_keys = vec![req_id.public_hex()];
    req_cfg.trust.trusted_keys = vec![seed_id.public_hex()];
    req_cfg.network.peers = vec![PeerConfig {
        name: "seed".into(),
        host: "127.0.0.1".into(),
        data_port: seed_port,
        usage_port: 19421,
        trusted: false,
        ed25519: seed_id.public_hex(),
    }];

    let registry = Arc::new(Mutex::new(Registry::default()));
    let coord_id = Identity::generate();
    tokio::spawn(async move {
        let _ = coordinator::serve("127.0.0.1".into(), coord_port, coord_id, registry).await;
    });

    let state = Arc::new(Mutex::new(SeedState::load(seed_cfg.clone(), seed_id.clone()).unwrap()));
    let state_c = state.clone();
    tokio::spawn(async move {
        let _ = seed::serve(state_c).await;
    });
    tokio::spawn(heartbeat_loop(seed_cfg, seed_id, state));
    tokio::time::sleep(std::time::Duration::from_millis(200)).await;

    assert!(!req_cfg.models.store_dir.join("tiny-qwen3/manifest.json").exists());
    let requester = Requester::new(req_cfg.clone(), req_id);
    let job_id = requester
        .submit(
            "Embed these prompts with tiny-qwen3: alpha | beta",
            false,
            Some("tiny-qwen3"),
        )
        .await
        .unwrap();
    let status = requester.status(&job_id).await.unwrap();
    assert!(status.error.is_none(), "{:?}", status.error);
    let stored = catalog::split_description(&req_cfg.models.store_dir, "tiny-qwen3").unwrap();
    assert_eq!(stored.content_hash, hash);
    let _ = std::fs::remove_dir_all(&base);
}
