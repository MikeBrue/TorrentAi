//! Discovery and spread: bootstrap learn, bad signatures, live-set expiry, meeting-point exchange, local jobs.

use std::sync::Arc;
use torrentai::agent::Requester;
use torrentai::config::{BootstrapEntry, Config};
use torrentai::coordinator::{self, Registry};
use torrentai::discovery::{self, announcement_from_descriptor, LiveSet};
use torrentai::frame::{Frame, FrameType};
use torrentai::identity::Identity;
use torrentai::messages::{json_payload, CapabilityDescriptor, StoredModelAd};
use torrentai::relay;
use torrentai::seed;
use tokio::sync::Mutex;

fn bootstrap_only(addr: &str) -> Config {
    let mut cfg = Config::loopback(std::env::temp_dir().join(format!(
        "tai-disc-{}",
        std::process::id()
    )));
    cfg.network.coordinator = "127.0.0.1".into();
    cfg.network.coordinator_port = 1;
    cfg.network.bootstrap = vec![BootstrapEntry {
        kind: "coordinator".into(),
        addr: addr.into(),
    }];
    cfg
}

fn seed_descriptor(id: &Identity) -> CapabilityDescriptor {
    CapabilityDescriptor {
        node_id: id.node_id(),
        ed25519_public: id.public_hex(),
        role: "seed".into(),
        hostname: "node-a.example".into(),
        gpu_model: String::new(),
        vram_mb: 0,
        ram_mb: 4096,
        sustained_tflops_x10: 1,
        reserved_vram_mb: 0,
        reserved_ram_mb: 1024,
        vram_free_mb: 0,
        used_reserved_vram_mb: 0,
        free_reserved_vram_mb: 0,
        stored_models: vec![StoredModelAd {
            model_id_hex: "ab".repeat(32),
            name: "tiny-open-v1".into(),
            precision: "fp32".into(),
            content_hash_hex: "cd".repeat(32),
            hot_in_memory: true,
            bytes: 16,
        }],
        protocol_version: 1,
        trust_score: 0,
        temperature_c: 0,
        idle: true,
        listen_host: "203.0.113.9".into(),
        data_port: 7420,
        usage_port: 7421,
        rtt_ms_ema: 0,
        uplink_mbps_ema: 0,
        downlink_mbps_ema: 0,
        relay_route: "relay.example:7440".into(),
    }
}

fn free_port() -> u16 {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    listener.local_addr().unwrap().port()
}

async fn start_coordinator(port: u16, registry: Arc<Mutex<Registry>>) -> Identity {
    let id = Identity::generate();
    let id_c = id.clone();
    tokio::spawn(async move {
        let _ = coordinator::serve("127.0.0.1".into(), port, id_c, registry).await;
    });
    tokio::time::sleep(std::time::Duration::from_millis(80)).await;
    id
}

#[tokio::test]
async fn bootstrap_only_node_learns_announced_seed() {
    let port = free_port();
    let registry = Arc::new(Mutex::new(Registry::default()));
    start_coordinator(port, registry).await;

    let seed_id = Identity::generate();
    let cap = seed_descriptor(&seed_id);
    let ann = announcement_from_descriptor(&seed_id, &cap, "relay.example:7440", 1);
    let seed_cfg = bootstrap_only(&format!("127.0.0.1:{port}"));
    discovery::announce_and_pull(&seed_cfg, &seed_id, &ann, &[])
        .await
        .expect("seed announce");

    let learner = Identity::generate();
    let learner_cfg = bootstrap_only(&format!("127.0.0.1:{port}"));
    assert!(learner_cfg.network.peers.is_empty());
    let learned = discovery::pull_from_bootstrap(&learner_cfg, &learner, &[])
        .await
        .expect("bootstrap pull");
    let found = learned
        .iter()
        .find(|a| a.ed25519_public == seed_id.public_hex())
        .expect("learned seed");
    assert_eq!(found.relay_route, "relay.example:7440");
    assert_eq!(found.stored_models[0].name, "tiny-open-v1");
    assert_eq!(found.reserved_ram_mb, 1024);
    let json = serde_json::to_string(found).unwrap();
    assert!(!json.contains("listen_host"));
    assert!(!json.contains("203.0.113.9"));
    assert!(!json.contains("node-a.example"));
    let desc = discovery::descriptor_from_announcement(found);
    assert!(desc.listen_host.is_empty());
}

#[tokio::test]
async fn bad_signature_is_rejected_and_not_forwarded() {
    let port = free_port();
    let registry = Arc::new(Mutex::new(Registry::default()));
    start_coordinator(port, registry.clone()).await;

    let seed_id = Identity::generate();
    let cap = seed_descriptor(&seed_id);
    let mut bad = announcement_from_descriptor(&seed_id, &cap, "relay.example:7440", 1);
    bad.signature_hex = "00".repeat(64);
    assert!(discovery::forward_checked(&bad).is_err());

    let addr = format!("127.0.0.1:{port}");
    let mut session = discovery::connect_meeting(&addr, &Identity::generate())
        .await
        .unwrap();
    session
        .send_frame(&Frame::new(FrameType::Announce, json_payload(&bad)))
        .await
        .unwrap();
    let reply = session.recv_frame().await.unwrap();
    assert_eq!(reply.frame_type, FrameType::AnnounceList);
    let list: discovery::AnnounceList = torrentai::messages::json_decode(&reply.payload).unwrap();
    assert!(list.announcements.is_empty());

    let learned = discovery::pull_from_bootstrap(
        &bootstrap_only(&addr),
        &Identity::generate(),
        &[],
    )
    .await
    .unwrap();
    assert!(learned.is_empty());
    assert!(!registry.lock().await.live.lock().await.contains_key(&seed_id.public_hex()));
}

#[tokio::test]
async fn stopped_heartbeats_drop_the_node_from_the_live_set() {
    let port = free_port();
    let registry = Arc::new(Mutex::new(Registry::with_live_timeout_ms(300)));
    start_coordinator(port, registry.clone()).await;

    let seed_id = Identity::generate();
    let cap = seed_descriptor(&seed_id);
    let ann = announcement_from_descriptor(&seed_id, &cap, "relay.example:7440", 1);
    let cfg = bootstrap_only(&format!("127.0.0.1:{port}"));
    discovery::announce_and_pull(&cfg, &seed_id, &ann, &[])
        .await
        .unwrap();
    assert!(registry
        .lock()
        .await
        .live
        .lock()
        .await
        .contains_key(&seed_id.public_hex()));

    tokio::time::sleep(std::time::Duration::from_millis(450)).await;
    let learned = discovery::pull_from_bootstrap(&cfg, &Identity::generate(), &[])
        .await
        .unwrap();
    assert!(learned
        .iter()
        .all(|a| a.ed25519_public != seed_id.public_hex()));
    assert!(!registry
        .lock()
        .await
        .live
        .lock()
        .await
        .contains_key(&seed_id.public_hex()));
}

#[tokio::test]
async fn announcement_learned_on_one_meeting_point_is_visible_on_another_after_exchange() {
    let port_a = free_port();
    let port_b = free_port();
    let reg_a = Arc::new(Mutex::new(Registry::default()));
    let reg_b = Arc::new(Mutex::new(Registry::default()));
    start_coordinator(port_a, reg_a.clone()).await;
    let id_b = start_coordinator(port_b, reg_b.clone()).await;

    let seed_id = Identity::generate();
    let cap = seed_descriptor(&seed_id);
    let ann = announcement_from_descriptor(&seed_id, &cap, "relay.example:7440", 1);
    discovery::announce_and_pull(
        &bootstrap_only(&format!("127.0.0.1:{port_a}")),
        &seed_id,
        &ann,
        &[],
    )
    .await
    .unwrap();

    let live_b = reg_b.lock().await.live.clone();
    discovery::exchange_once(&id_b, &live_b, &format!("127.0.0.1:{port_a}"))
        .await
        .expect("exchange");

    let learned = discovery::pull_from_bootstrap(
        &bootstrap_only(&format!("127.0.0.1:{port_b}")),
        &Identity::generate(),
        &[],
    )
    .await
    .unwrap();
    assert!(learned
        .iter()
        .any(|a| a.ed25519_public == seed_id.public_hex()));
}

#[tokio::test]
async fn relay_meeting_point_accepts_signed_announce_and_keeps_blind_register() {
    let port = free_port();
    let live = Arc::new(Mutex::new(LiveSet::default()));
    let live_c = live.clone();
    tokio::spawn(async move {
        let _ = relay::serve_meeting_with_live(
            "127.0.0.1".into(),
            port,
            Identity::generate(),
            live_c,
            vec![],
            30,
        )
        .await;
    });
    tokio::time::sleep(std::time::Duration::from_millis(80)).await;

    let seed_id = Identity::generate();
    let cap = seed_descriptor(&seed_id);
    let ann = announcement_from_descriptor(&seed_id, &cap, &format!("127.0.0.1:{port}"), 1);
    let mut cfg = bootstrap_only(&format!("127.0.0.1:{port}"));
    cfg.network.bootstrap[0].kind = "relay".into();
    discovery::announce_and_pull(&cfg, &seed_id, &ann, &[])
        .await
        .expect("relay announce");
    assert!(live.lock().await.contains_key(&seed_id.public_hex()));

    let client = relay::RelayClient::connect(&format!("127.0.0.1:{port}"), seed_id.public_bytes())
        .await
        .expect("blind relay register still works");
    let _ = client;
}

#[tokio::test]
async fn unreachable_bootstrap_still_runs_local_job() {
    let base = std::env::temp_dir().join(format!("tai-disc-local-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    let mut cfg = Config::loopback(base.clone());
    cfg.parser.backend = "heuristic".into();
    cfg.network.coordinator = "127.0.0.1".into();
    cfg.network.coordinator_port = 1;
    cfg.network.nodemon = "127.0.0.1".into();
    cfg.network.nodemon_port = 1;
    cfg.network.bootstrap = vec![
        BootstrapEntry {
            kind: "coordinator".into(),
            addr: "127.0.0.1:1".into(),
        },
        BootstrapEntry {
            kind: "relay".into(),
            addr: "127.0.0.1:1".into(),
        },
    ];
    cfg.resources.cpu_seed = true;
    seed::install_fixture(&cfg).unwrap();
    let identity = Identity::generate();
    let requester = Requester::new(cfg, identity);
    let job_id = requester
        .submit(
            "Embed these prompts with tiny-open-v1: alpha beta | gamma delta",
            false,
            Some("tiny-open-v1"),
        )
        .await
        .expect("local job");
    let status = requester.status(&job_id).await.unwrap();
    assert!(status.error.is_none(), "{:?}", status.error);
    let result = status.result.unwrap_or_default();
    assert!(result.contains("verified_chunks=2"), "{result}");
    assert!(requester.local_chunks.load(std::sync::atomic::Ordering::Relaxed) >= 2);
}

#[test]
fn shipped_bootstrap_uses_placeholder_hosts() {
    let list = discovery::shipped_bootstrap();
    assert_eq!(list[0].addr, "coord.example:7422");
    assert_eq!(list[1].addr, "relay.example:7440");
}
